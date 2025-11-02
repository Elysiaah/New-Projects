
import json
import sys
import os

from typing import Optional, Dict, List, Union, Tuple
from langchain.chat_models.base import BaseChatModel
from langchain_community.vectorstores import Chroma

import tkinter as tk
from tkinter import scrolledtext

import tkinter as tk
from tkinter import scrolledtext
from tkinter import filedialog


from langchain.memory import ConversationBufferMemory

from typing import Optional, Dict, List

from langchain.memory import ConversationBufferMemory

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chat_models.base import BaseChatModel
from style_extract import extract_conversational_style, generate_prompt_style_block

import tkinter as tk
from tkinter import simpledialog, messagebox
import json
import re

communication_practice_methods = {
    "NVC Observation Practice":
        "Help the user practice Nonviolent Communication by providing scenarios where the user distinguishes between observations and evaluations, "
        "asking the user to rewrite evaluative statements into neutral observations without judgment, and giving feedback and examples.",
    
    "NVC Feeling Identification":
        "Guide the user to accurately identify and name feelings in various situations, offering prompts or role-play conversations where the user describes emotions, "
        "and suggest richer emotional vocabulary when needed.",
    
    "NVC Needs Identification":
        "Assist the user in recognizing underlying needs behind feelings by presenting situations and prompting the user to articulate the needs clearly, "
        "providing guidance and examples to deepen understanding.",
    
    "NVC Requests Formulation":
        "Support the user in formulating clear, doable requests instead of demands by giving practice dialogues and helping rephrase statements to express needs and requests compassionately.",
    
    "Clarity And Paraphrasing":
        "Engage the user in active listening exercises by providing statements that the user must paraphrase back to confirm understanding, "
        "correcting paraphrases and guiding the user to ask clarifying questions to improve communication clarity."
}

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and PyInstaller """
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)


class Agent:
    def __init__(self, name: str, model: Optional[BaseChatModel] = None, user_persona: Optional[str] = None):
        self.name = name
        self.model = model
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        self.stores: Dict[str, Chroma] = {}
        self.embeddings = HuggingFaceEmbeddings(model_name=resource_path("./local_model"))
        self.user_persona = user_persona

    def get_conversation_history(self) -> str:
        history = []
        for msg in self.memory.chat_memory.messages:
            if msg.type == "human":
                history.append(f"User: {msg.content}")
            else:
                history.append(f"{self.name}: {msg.content}")
        return "\n".join(history)

    def _build_context_prompt(self, user_input: str, control_prompt: str) -> str:
        history = self.get_conversation_history()
        prompt = f"""
**Instruction**
Respond naturally and helpfully to the user. Ensure that your reply is in the **same language** as the user's **current input**, regardless of previous messages, and only use one language inone response.
{control_prompt.strip()}

**User Profile**
{self.user_persona if self.user_persona else '(No personalized information provided)'}

**Conversation History**
{history if history else '(No history available)'}

**Current User Input**
{user_input.strip()}
"""
        return prompt



    def set_RAG_id(self, task_name):
        self.RAG_id = task_name


    def chat(self, sample_input: Dict = dict(),
             control_prompt: str = "Answer the question using the reference materials and conversation history:",
             k: int = 4):

        def handle_user_input(user_input: str):
            chat_area.insert(tk.END, f"\n🧍 You: {user_input}", "right")
            chat_area.insert(tk.END, "\n")
            chat_area.insert(tk.END, f"\n🤖 {self.name}: ", "left")  # Print bot name once
            chat_area.see(tk.END)
            window.update_idletasks()

            query = sample_input.get(user_input, user_input)
            active_stores = [key for key in ["reference", "dialogue", "facts"] if key in self.stores]
            prompt = self._build_context_prompt(query, control_prompt)

            response_parts = []

            def on_token(token):
                chat_area.insert(tk.END, token, "left")
                chat_area.see(tk.END)
                chat_area.update()
                response_parts.append(token)

            try:
                if not active_stores:
                    response = self.model.invoke(prompt, on_token=on_token)
                    if not response_parts and response:
                        # Non-streaming fallback: insert full response
                        chat_area.insert(tk.END, response, "left")
                        response_parts.append(response)
                else:
                    annotated_contexts = []
                    for store in active_stores:
                        retriever = Chroma(
                            persist_directory=f"./{self.RAG_id}/chroma_{store}_db",
                            embedding_function=self.embeddings
                        ).as_retriever(search_kwargs={"k": max(1, k // len(active_stores))})
                        documents = retriever.invoke(query)
                        if documents:
                            header = {
                                "reference": "**Reference Excerpts**\n",
                                "facts": "**Factual Information**\n"
                            }.get(store, f"{store.capitalize()}:\n")
                            content = "\n".join(doc.page_content for doc in documents)
                            annotated_contexts.append(f"{header}{content}")

                    full_context = "\n\n".join(annotated_contexts)
                    full_prompt = f"{prompt}\n\n{full_context}"
                    response = self.model.invoke(full_prompt, on_token=on_token)
                    if not response_parts and response:
                        chat_area.insert(tk.END, response, "left")
                        response_parts.append(response)

            except TypeError as e:
                print("[Fallback] TypeError during streaming:", e)
                if not active_stores:
                    response = self.model.invoke(prompt)
                else:
                    full_context = "\n\n".join(annotated_contexts)
                    full_prompt = f"{prompt}\n\n{full_context}"
                    response = self.model.invoke(full_prompt)
                chat_area.insert(tk.END, response, "left")
                response_parts = [response]

            response_combined = "".join(response_parts)
            self.memory.save_context({"input": user_input}, {"output": response_combined})
            chat_area.insert(tk.END, "\n")  # New line after bot response
            chat_area.see(tk.END)


        def send_message():
            user_input = entry.get().strip()
            if user_input:
                entry.delete(0, tk.END)
                handle_user_input(user_input)

        def exit_chat():
            window.quit()
            window.destroy()

        window = tk.Tk()
        window.title(f"Chat with {self.name}")
        window.geometry("700x700")

        chat_area = scrolledtext.ScrolledText(window, wrap=tk.WORD, font=("Arial", 12))
        chat_area.tag_configure("left", justify='left')
        chat_area.tag_configure("right", justify='right')
        chat_area.tag_configure("system", foreground="gray", font=("Arial", 10, "italic"))
        chat_area.insert(tk.END, "💡 Tip: Click the 'Exit' button to finish the conversation.\n\n", "system")
        chat_area.pack(padx=10, pady=(10, 5), fill=tk.BOTH, expand=True)

        if sample_input:
            sample_button_frame = tk.Frame(window)
            for key in sample_input:
                value = sample_input[key]
                btn = tk.Button(sample_button_frame, text=key, font=("Arial", 10), width=20,
                                command=lambda v=value: handle_user_input(v))
                btn.pack(side=tk.LEFT, padx=5, pady=5)
            sample_button_frame.pack(padx=10, pady=(0, 5))

        entry = tk.Entry(window, font=("Arial", 12))
        entry.pack(padx=10, pady=(0, 5), fill=tk.X)
        entry.bind("<Return>", lambda event: send_message())

        button_panel = tk.Frame(window)
        button_panel.pack(pady=(0, 10))

        send_button = tk.Button(button_panel, text="Send", command=send_message, font=("Arial", 12))
        send_button.pack(side=tk.LEFT, padx=5)

        exit_button = tk.Button(button_panel, text="Exit", command=exit_chat, font=("Arial", 12), fg="red")
        exit_button.pack(side=tk.LEFT, padx=5)

        window.mainloop()
        return "Conversation ended."

# Part 2: Simulator Class



class Simulator(Agent):
    def __init__(self, name: str, model=None, simulated_type: bool = True,
                 description: str = "", user_persona: str = "", master=None):
        super().__init__(name=name, model=model, user_persona=user_persona)
        self.simulated_type = simulated_type
        self.description = description
        self.master = master  # The root window or parent for dialogs

    def simulate(self, conclusions: list, training_goals: list) -> str:
        self.training_goals = training_goals
        if self.simulated_type:
            training_goals_str = "\n".join(self.training_goals)
            prompt = f"""Simulate the following scenario: {self.description}

The conversation partner in this scenario has the following characteristics:
{", ".join(conclusions) if conclusions else "None"}

Communication Skill Training Goals:
{training_goals_str}

Your task:
Simulate a realistic dialogue for the above scenario and subtly guide the user to improve their communication skills. Do not reveal that you are assisting in training.
"""
        else:
            training_goals_str = "\n".join(self.training_goals)
            prompt = f"""Simulate the following persona: {self.description}

This persona has the following characteristics:
{", ".join(conclusions) if conclusions else "None"}

Communication Skill Training Goals:
{training_goals_str}

Your task:
Simulate this persona's dialogue with the user and subtly help them practice communication skills. Avoid disclosing that this is part of a training process.
"""
        self.chat(control_prompt=prompt)
        return self.get_conversation_history()

    def mimic_style_from_json(self, conversation_json: dict):
        speakers = sorted(set(turn.get("speaker") for turn in conversation_json.get("conversation", [])))
        if not speakers or speakers == '':
            messagebox.showinfo("No Speakers", "No speakers found in the conversation JSON.", parent=self.master)
            return

        speakers_str = ", ".join(speakers)
        msg = f"Available speakers: {speakers_str}\n\nEnter the speaker to mimic:"
        speaker = simpledialog.askstring("Select Speaker", msg, parent=self.master)
        if speaker is None:
            raise ValueError("No speaker selected.")
        speaker = speaker.strip()
        if speaker not in speakers:
            raise ValueError(f"Speaker '{speaker}' not found in the conversation.")

        utterances = [turn["text"] for turn in conversation_json.get("conversation", []) if turn.get("speaker") == speaker]
        combined_text = "\n".join(utterances)
        if not combined_text.strip():
            raise ValueError(f"No dialogue found for speaker '{speaker}'")

        style_features = extract_conversational_style(combined_text)
        style_prompt = generate_prompt_style_block(style_features)
        self.description += "\n\n" + style_prompt

    def set_simulation_context(self):
        manual_context = simpledialog.askstring("Simulation Context", "Write a brief description of the context to simulate:", parent=self.master)
        if manual_context is None:
            manual_context = ""
        self.description += f"\n\n[Scenario Description]\n{manual_context}"

        choice = messagebox.askyesno("Load Conversation", "Do you want to load a conversation JSON file to replicate or extend?", parent=self.master)
        if not choice:
            return

        json_path = filedialog.askopenfilename(title="Select Conversation JSON File", filetypes=[("JSON files", "*.json")], parent=self.master)
        if not json_path:
            messagebox.showwarning("No File Selected", "No JSON file was selected.", parent=self.master)
            return

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                conversation = data.get("conversation", [])
                if not conversation or not isinstance(conversation, list):
                    messagebox.showerror("Invalid Format", "Invalid conversation format in JSON file.", parent=self.master)
                    return
        except Exception as e:
            messagebox.showerror("File Load Error", f"Error loading JSON file: {e}", parent=self.master)
            return



        mode_msg = ("Choose how to use this turn:\n"
                    "1. Replicate the tone and restart from the beginning\n"
                    "2. Extend the dialogue from this point\n"
                    "3. Create your own interpretation")
        mode = simpledialog.askstring("Select Mode", mode_msg, parent=self.master)
        if mode == "1":
            context_text = f"""Replicate the following scenario and adopt its tone and style. Start the simulated conversation from the beginning:
Original Dialogue: {json.dumps(conversation, ensure_ascii=False, indent=2)}"""
        elif mode == "2":
            context_text = f"""Simulate and continue the scenario naturally. Start the new conversation at the end of the original:
Original Dialogue: {json.dumps(conversation, ensure_ascii=False, indent=2)}"""
        elif mode == "3":
            user_context = simpledialog.askstring("User Interpretation", "Enter your interpretation or desired extension:", parent=self.master)
            if user_context is None:
                user_context = ""
            context_text = f"""Simulate the following scenario:
User-defined interpretation: {user_context}
Original Dialogue: {json.dumps(conversation, ensure_ascii=False, indent=2)}"""
        else:
            messagebox.showwarning("Invalid Input", "Invalid mode input. Aborting simulation setup.", parent=self.master)
            return

        self.description += f"\n\n[Simulation Context]\n{context_text}"



# Part 3: Analyzer Class

class Analyzer(Agent):
    def __init__(self, name: str, model=None, analyze_type: bool = True,
                 description: str = "", user_persona: str = ""):
        super().__init__(name, model, user_persona=user_persona)
        self.analyze_type = analyze_type
        self.description = description

    def guided_conversation(self,
                            conversation_data: Union[dict, str],
                            conclusions: list,
                            skills_status: dict,
                            sample_input: Dict = communication_practice_methods,
                            training_goals: Optional[List[str]] = None
                            ) -> Tuple[dict, dict]:

        if self.analyze_type:
            prompt = f"""Please analyze the following conversation:

Conversation Background:
{self.description}

Conversation Content:
{conversation_data if isinstance(conversation_data, str) else json.dumps(conversation_data, indent=2, ensure_ascii=False)}

Previous Conclusions (May be inaccurate, open to revision):
{", ".join(conclusions) if conclusions else "None"}

Skill Performance (1: Success / 0: Failure):
{json.dumps(skills_status, indent=2, ensure_ascii=False)}

Target Communication Skills for Focus:
{", ".join(training_goals) if training_goals else "None"}

Your Task:
Discuss the themes, situational features, user communication performance, and improvement strategies based on the conversation. Focus especially on the target skills.
"""
        else:
            prompt = f"""Please analyze the following conversation:

Conversation Partner:
{self.description}

Conversation Content:
{conversation_data if isinstance(conversation_data, str) else json.dumps(conversation_data, indent=2, ensure_ascii=False)}

Previous Conclusions (May be inaccurate, open to revision):
{", ".join(conclusions) if conclusions else "None"}

Skill Performance (1: Success / 0: Failure):
{json.dumps(skills_status, indent=2, ensure_ascii=False)}

Target Communication Skills you should Focus on:
{", ".join(training_goals) if training_goals else "None"}

Your Task:
Discuss with user about the partner's characteristics, user communication performance, and improvement strategies. Focus especially on the target skills.
"""

        self.chat(control_prompt=prompt, sample_input=sample_input)
        history = self.get_conversation_history()

        new_conclusions = self.model.invoke(f"""Analyze the following conversation and revise the conclusions:
{history}

Instructions:
- Examine the discussion's insights.
- Identify any user feedback on simulator inaccuracies.
- Update the conclusions: record simulator inaccuracies to remind simulator mimic better, revise incorrect points, and add new insights.

Maintain JSON format, be like: "conclusions": [# a list of conclusions]. Do not return any explanation or commentary.
Current conclusions JSON:
{json.dumps({"conclusions": conclusions}, ensure_ascii=False)}

Output:
Updated conclusions JSON.
""")
        print("Updated Conclusions:", new_conclusions)

        new_skills_status = self.model.invoke(f"""Analyze the following conversation to revise the skill performance data:
{history}

Instructions:
- Review communication performance.
- The key of the output JSON should be a discription of a communication skills, and the discriptions should be specific rather than vague, may include reaction under a certain situation, such as "stay calm when humiliated". 
- Mark success (1) or failure (0).
- Add any new skills identified in the dialogue.
- Follow existing JSON structure.

Maintain JSON format. Do not return any explanation or commentary.
Current skills status JSON:
{json.dumps(skills_status, indent=2, ensure_ascii=False)}

Output:
Updated skills status JSON.
""")
        print("Updated Skill Status:", new_skills_status)

        return new_conclusions, new_skills_status

    def summarize_conversation_facts(self, conversation_data: Union[dict, str]) -> str:
        prompt = f"""Below is a transcript of a conversation between a user and an AI assistant. Please extract factual information only.

Focus on verifiable details such as people, events, times, opinions, and context.
Ignore emotional expressions, courtesies, repetitions, or fictional content.
List the facts clearly and concisely.

{conversation_data}

Provide the list of factual points in English only:
"""

        print("Summarizing factual information from the conversation...")
        response = self.model.invoke(prompt)
        print("[Summary Result]" + response)

        return response




