from tkinter import messagebox, simpledialog
import os
import sys
import json
import re
from typing import Optional, Union, Dict, List
from Weighted_BKT import TaskSimilarityWeightedBKT
from langchain.chat_models.base import BaseChatModel
from agentcode import Simulator, Analyzer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import JSONLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from model import QwenChatModel, LLaMA3_2ChatModel

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and PyInstaller """
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)



class TaskAgent:
    def __init__(self, name: str, directory: str, task_type: bool, chat_model: Optional[BaseChatModel] = QwenChatModel(api_key=os.getenv("DASHSCOPE_API_KEY")), fine_tuned_model: Optional[BaseChatModel] = LLaMA3_2ChatModel()):
        self.name = name
        self.task_type = task_type
        self.chat_model = chat_model
        self.fine_tuned_model = fine_tuned_model or chat_model
        self.task_description = ""
        self.user_persona = ""
        self.reference_path = None
        self.dialogue_path_list = []

        self.dialogue_fact_path = os.path.join(directory, "dialogue_facts.txt")
        self.skills_status_path = os.path.join(directory, "skills_status.json")
        self.conclusions_path = os.path.join(directory, "conclusions.json")
        self.skills_history_path = os.path.join(directory, "skills_history.json")

        self.prompt_fn = lambda msg: simpledialog.askstring("Prompt", msg)
        self.confirm_fn = lambda msg: messagebox.askyesno("Confirm", msg)

        default_data = dict()
        default_data["skills_status"] = {"Sample Skill 1": 1, "Sample Skill 2": 0}
        default_data["conclusions"] = {"conclusions": ["Sample Conclusion 1", "Sample Conclusion 2"]}
        default_data["skills_history"] = {"Sample Skill 1 History": [0, 1], "Sample Skill 2 History": [0, 0]}

        for path in [self.skills_status_path, self.conclusions_path, self.dialogue_fact_path, self.skills_history_path]:
            if not os.path.exists(path):
                dir_name = os.path.dirname(path)
                if dir_name:
                    os.makedirs(dir_name, exist_ok=True)
                with open(path, 'w', encoding='utf-8') as f:
                    if path.endswith('.json'):
                        json.dump(default_data[os.path.basename(path).split(".")[0]], f, ensure_ascii=False, indent=2)
                    else:
                        f.write("")

        self.bkt_model = TaskSimilarityWeightedBKT(K=3, lr=0.01)
        self.bkt_training_threshold = 10

        self.embeddings = HuggingFaceEmbeddings(model_name=resource_path("./local_model"))
        self.stores: Dict[str, Chroma] = {}
        self.load_sources("facts", self.dialogue_fact_path)
        self.meta_path = os.path.join(directory, "meta.json")
        self._load_meta()

    def _load_meta(self):
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                self.task_description = meta.get("task_description", "")
                self.user_persona = meta.get("user_persona", "")
    
    def _save_meta(self):
        meta = {
            "task_description": self.task_description,
            "user_persona": self.user_persona
        }
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def set_task_descriptions(self, description: str):
        self.task_description = description
        self._save_meta()

    def set_user_persona(self, persona: str):
        self.user_persona = persona
        self._save_meta()       

    def load_RAG_reference(self, path: str):
        self.reference_path = path
        self.load_sources("reference", path)

    def load_sources(self, source_type: str, path: str):
        def loader_cls_by_extension(file_path: str):
            if file_path.endswith(".json"):
                return lambda p: JSONLoader(file_path=p, jq_schema=".text", text_content=True)
            else:
                return lambda p: TextLoader(p, encoding='utf-8')

        docs = []
        if os.path.isfile(path):
            print(f"loading one file as {source_type} data: {path}")
            loader = loader_cls_by_extension(path)(path)
            docs = loader.load()
        elif os.path.isdir(path):
            print(f"loading a folder of {source_type} data: {path}")
            loader = DirectoryLoader(path, glob="**/*.*", loader_cls=loader_cls_by_extension)
            docs = loader.load()
        else:
            raise ValueError(f"Invalid Path：{path}")

        print(f"load {len(docs)} files as {source_type} data")

        splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=200)
        splits = splitter.split_documents(docs)

        if splits:
            self.stores[source_type] = Chroma.from_documents(splits, self.embeddings, persist_directory=f"./{self.name}/chroma_{source_type}_db")

        def clear_all_RAG_references(self):
        # Remove all vector stores except "facts"
            keys_to_remove = [key for key in self.stores if key != "facts"]
            for key in keys_to_remove:
                # Optionally delete the persisted chroma db directory
                db_dir = f"./{self.name}/chroma_{key}_db"
                if os.path.exists(db_dir):
                    import shutil
                    shutil.rmtree(db_dir)
                del self.stores[key]
            
            self.reference_path = None
            print("All RAG references cleared (except 'facts').")

    def load_simulated_dialogues(self, dialogue_path_list: list):
        self.dialogue_path_list = dialogue_path_list

    def _update_skills_history(self, skills_performance: dict):
        with open(self.skills_history_path, 'r', encoding='utf-8') as f:
            history = json.load(f)
        for task, val in skills_performance.items():
            history.setdefault(task, []).append(val)
        with open(self.skills_history_path, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    def _select_training_goals_from_bkt(self, skills_history: dict):
        goals = []
        for task, history in skills_history.items():
            if len(history) >= self.bkt_training_threshold:
                mastery = self.bkt_model.predict(history)
                if mastery < 0.6:
                    goals.append(task)
        return goals

    def simulate_task(self):
        with open(self.skills_history_path, 'r', encoding='utf-8') as f:
            skills_history = json.load(f)

        training_goals = self._select_training_goals_from_bkt(skills_history)

        with open(self.conclusions_path, 'r', encoding='utf-8') as f:
            conclusions = json.load(f)["conclusions"]

        simulator = Simulator(name=self.name + "_simulator", model=self.fine_tuned_model, simulated_type=self.task_type, description=self.task_description, user_persona=self.user_persona)
        simulator.set_RAG_id(self.name)
        simulator.stores = self.stores
        simulator.description = self.task_description

        dialogues = {"conversation": []}
        if self.dialogue_path_list:
            for dialogue_path in self.dialogue_path_list:
                if dialogue_path.endswith('.json'):
                    with open(dialogue_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        conversation = data.get("conversation", [])
                        if isinstance(conversation, list):
                            dialogues["conversation"].extend(conversation)
                        else:
                            print(f"Warning: conversation format invalid in {dialogue_path}")

        simulator.mimic_style_from_json(dialogues)
        simulator.set_simulation_context()
        history = simulator.simulate(conclusions=conclusions, training_goals=training_goals)
        self.analyze_task(history=history, if_simulated=True, conclusions=conclusions, training_goals=training_goals)

    def analyze_task(self, history: Union[dict, str], if_simulated: bool = False, conclusions=None, training_goals: Optional[List[str]] = None):
        with open(self.skills_history_path, 'r', encoding='utf-8') as f:
            skill_history = json.load(f)

        if training_goals is None:
            training_goals = self._select_training_goals_from_bkt(skill_history)

        if isinstance(history, str) and history.endswith('.json'):
            with open(history, 'r', encoding='utf-8') as f:
                history = json.load(f)

        if conclusions is None:
            with open(self.conclusions_path, 'r', encoding='utf-8') as f:
                conclusions = json.load(f)["conclusions"]

        with open(self.skills_status_path, 'r', encoding='utf-8') as f:
            skills_status = json.load(f)

        analyzer = Analyzer(name=self.name + "_analyzer", model=self.chat_model, user_persona=self.user_persona )
        analyzer.stores = self.stores
        analyzer.set_RAG_id(self.name)
        analyzer.description = self.task_description

        new_conclusions, new_skills_status = analyzer.guided_conversation(
            conversation_data=history,
            conclusions=conclusions,
            skills_status=skills_status,
            training_goals=training_goals
        )

        with open(self.conclusions_path, 'w', encoding='utf-8') as f:
            f.write(re.search(r'\{.*\}', new_conclusions, re.DOTALL).group(0))

        with open(self.skills_status_path, 'w', encoding='utf-8') as f:
            f.write(re.search(r'\{.*\}', new_skills_status, re.DOTALL).group(0))

        new_skills_status = json.loads(new_skills_status)
        self._update_skills_history(new_skills_status)

        if any(len(record) >= self.bkt_training_threshold for record in skill_history.values()):
            if self.confirm_fn("BKT model training is recommended based on accumulated performance data. Train now?"):
                for skill in skill_history.keys():
                    if len(skill_history[skill]) >= self.bkt_training_threshold:
                        self.bkt_model.train_on_target_task(task_data=skill_history[skill], target_task=skill, epochs=30)

        if not if_simulated:
            response = analyzer.summarize_conversation_facts(conversation_data=history)
            with open(self.dialogue_fact_path, "a") as f:
                f.write("\n")
                f.write(response)
