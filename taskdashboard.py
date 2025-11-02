import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import os
import shutil
import webbrowser
import datetime
from taskagent import TaskAgent
from extract_dialogue import extract_chat_conversation

class TaskDashboard:
    def __init__(self, task_agents: dict = dict()):
        self.task_agents = task_agents  # name -> TaskAgent instance
        self.window = tk.Tk()
        self.window.title("Task Agent Dashboard")
        self.window.geometry("1000x600")

        self.left_frame = tk.Frame(self.window, width=200, bg="#f0f0f0")
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y)

        self.separator = tk.Frame(self.window, width=2, bg="gray")
        self.separator.pack(side=tk.LEFT, fill=tk.Y, padx=2, pady=5)

        self.right_frame = tk.Frame(self.window, width=400)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.middle_frame = tk.Frame(self.window, width=400, bg="#f8f8f8")
        self.middle_frame.pack(side=tk.LEFT, fill=tk.Y)

        self.task_buttons = {}

        self.task_list_label = tk.Label(self.left_frame, text="Tasks", font=("Arial", 12, "bold"), bg="#f0f0f0")
        self.task_list_label.pack(pady=10)

        self.task_button_frame = tk.Frame(self.left_frame, bg="#f0f0f0")
        self.task_button_frame.pack(fill=tk.Y, expand=True)

        self.new_task_button = tk.Button(self.left_frame, text="+ New Task", command=self.create_new_task)
        self.new_task_button.pack(pady=10)

        self.current_task_name = None


        self._auto_load_tasks()


        self.window.mainloop()

    def _auto_load_tasks(self):
        for folder in os.listdir("."):
            folder_path = os.path.join(".", folder)

            if os.path.isdir(folder_path):
                expected_files = [
                    "dialogue_facts.txt",
                    "skills_status.json",
                    "conclusions.json",
                    "skills_history.json"
                ]
                if all(os.path.exists(os.path.join(folder_path, f)) for f in expected_files):
                    if folder not in self.task_agents:
                        try:
                            self.task_agents[folder] = TaskAgent(name=folder, directory=folder, task_type=True)
                            self.add_task_button(folder)
                        except Exception as e:
                            print(f"Failed to load task '{folder}': {e}")
    def _auto_load_tasks(self):
        for folder in os.listdir("."):
            folder_path = os.path.join(".", folder)
            if not os.path.isdir(folder_path):
                continue

            expected_files = [
                "dialogue_facts.txt",
                "skills_status.json",
                "conclusions.json",
                "skills_history.json"
            ]

            missing = [f for f in expected_files if not os.path.exists(os.path.join(folder_path, f))]
            if missing:
                print(f"[SKIP] {folder}: missing {missing}")
                continue

            if folder not in self.task_agents:
                try:

                    agent = TaskAgent(name=folder, directory=folder, task_type=True)
                    self.task_agents[folder] = agent
                    self.add_task_button(folder)
                except Exception as e:
                    print(f"[ERROR] Failed to load task '{folder}': {e}")



    def add_task_button(self, task_name):
        button = tk.Button(self.task_button_frame, text=task_name, width=20, command=lambda: self.display_task(task_name))
        button.pack(pady=2)
        self.task_buttons[task_name] = button

    def create_new_task(self):
        task_name = tk.simpledialog.askstring("New Task", "Enter task name:")
        if not task_name:
            return
        if task_name in self.task_agents:
            messagebox.showerror("Error", "Task already exists!")
            return
        os.makedirs(task_name, exist_ok=True)
        self.task_agents[task_name] = TaskAgent(name=task_name, directory=task_name, task_type=True)
        self.add_task_button(task_name)

    def display_task(self, task_name):
        for widget in self.middle_frame.winfo_children():
            widget.destroy()
        for widget in self.right_frame.winfo_children():
            widget.destroy()

        self.current_task_name = task_name
        agent = self.task_agents[task_name]

        tk.Label(self.middle_frame, text=f"Task: {task_name}", font=("Arial", 14, "bold")).pack(pady=10)

        file_buttons_frame = tk.Frame(self.middle_frame)
        file_buttons_frame.pack(pady=5)

        files = [agent.dialogue_fact_path, agent.skills_status_path, agent.conclusions_path, agent.skills_history_path]

        for file in files:
            btn = tk.Button(file_buttons_frame, text=os.path.basename(file), width=30,
                            command=lambda f=file: self.open_file_in_explorer(f))
            btn.pack(pady=3)

        view_sim_btn = tk.Button(file_buttons_frame, text="📁 Simulated Conversations", bg="#deeaf6", font=("Arial", 10),
                                 command=lambda: self.open_task_subfolder(task_name, "simulated_conversations"))
        view_sim_btn.pack(pady=3)

        view_analysis_btn = tk.Button(file_buttons_frame, text="📁 Analyzed Conversations", bg="#fff2cc", font=("Arial", 10),
                                      command=lambda: self.open_task_subfolder(task_name, "analyzed_skills"))
        view_analysis_btn.pack(pady=3)

        desc_btn = tk.Button(self.right_frame, text="✏ Edit Description", bg="#e7e6e6", font=("Arial", 10),
                             command=lambda: self.modify_task_description(task_name))
        desc_btn.pack(pady=8)

        # Add user persona button
        persona_btn = tk.Button(self.right_frame, text="🧠 Set User Persona", bg="#d9ead3", font=("Arial", 10),
                                command=lambda: self.set_user_persona(task_name))
        persona_btn.pack(pady=8)


        simulate_btn = tk.Button(self.right_frame, text="▶ Simulate Task", bg="#d1e7dd", font=("Arial", 11),
                                 command=lambda: self.simulate_task_with_dialogue(task_name))
        simulate_btn.pack(pady=8)

        analyze_btn = tk.Button(self.right_frame, text="🔍 Analyze Task", bg="#fce5cd", font=("Arial", 11),
                                command=lambda: self.analyze_task_with_file(task_name))
        analyze_btn.pack(pady=8)

        load_ref_btn = tk.Button(self.right_frame, text="📂 Load Reference", bg="#cfe2f3", font=("Arial", 10),
                                 command=lambda: self.load_reference(task_name))
        load_ref_btn.pack(pady=8)

        clear_rag_btn = tk.Button(self.right_frame, text="🧹 Clear RAG", bg="#f8d7da", font=("Arial", 10),
                                  command=lambda: self.clear_rag_references(task_name))
        clear_rag_btn.pack(pady=8)

        delete_btn = tk.Button(self.right_frame, text="❌ Delete Task", bg="#ffcccc", font=("Arial", 10, "bold"),
                               command=lambda: self.delete_task(task_name))
        delete_btn.pack(pady=12)

    def modify_task_description(self, task_name):
        current = self.task_agents[task_name].task_description
        new_desc = simpledialog.askstring("Edit Task Description", "Enter new description:", initialvalue=current)
        if new_desc is not None:
            self.task_agents[task_name].set_task_descriptions(new_desc)
            messagebox.showinfo("Updated", "Task description updated successfully.")


    def set_user_persona(self, task_name):
        agent = self.task_agents[task_name]
        current_persona = getattr(agent, "user_persona", "")
        
        new_persona = simpledialog.askstring("Set User Persona", "Describe the user persona:", initialvalue=current_persona)
        
        if new_persona is not None:
            try:
                agent.set_user_persona(new_persona)
                messagebox.showinfo("Updated", "User persona updated successfully.")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to set user persona:\n{str(e)}")

    def simulate_task_with_dialogue(self, task_name):
        file_paths = filedialog.askopenfilenames(title="Select Dialogue JSON or Image Files",
                                                 filetypes=[("Supported Files", "*.json *.png *.jpg *.jpeg")])
        json_paths = []
        for file in file_paths:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                json_path = file + ".converted.json"
                extract_chat_conversation(file, json_path)
                json_paths.append(json_path)
            else:
                json_paths.append(file)
        if json_paths:
            self.task_agents[task_name].load_simulated_dialogues(json_paths)
            self._copy_to_history_folder(task_name, json_paths, "simulated_conversations")
            self.task_agents[task_name].simulate_task()

    def analyze_task_with_file(self, task_name):
        file_path = filedialog.askopenfilename(title="Select a Conversation JSON or Image File",
                                               filetypes=[("Supported Files", "*.json *.png *.jpg *.jpeg")])
        if not file_path:
            return
        if file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            converted = file_path + ".converted.json"
            extract_chat_conversation(file_path, converted)
            file_path = converted
        self._copy_to_history_folder(task_name, [file_path], "analyzed_skills")
        self.task_agents[task_name].analyze_task(history=file_path)

    def load_reference(self, task_name):
        path = filedialog.askopenfilename(title="Select Reference File or Directory")
        if not path:
            return
        try:
            self.task_agents[task_name].load_RAG_reference(path)
            messagebox.showinfo("Success", f"Reference loaded from:\n{path}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def clear_rag_references(self, task_name):
        self.task_agents[task_name].clear_all_RAG_references()
        messagebox.showinfo("RAG Cleared", "All RAG references have been cleared.")

    def delete_task(self, task_name):
        if not messagebox.askyesno("Confirm", f"Are you sure you want to delete task '{task_name}' and all its data?"):
            return
        try:
            folder = os.path.abspath(task_name)
            if os.path.exists(folder):
                shutil.rmtree(folder)
            del self.task_agents[task_name]
            self.task_buttons[task_name].destroy()
            if self.current_task_name == task_name:
                for widget in self.middle_frame.winfo_children():
                    widget.destroy()
                for widget in self.right_frame.winfo_children():
                    widget.destroy()
                self.current_task_name = None
            messagebox.showinfo("Deleted", f"Task '{task_name}' and its data have been deleted.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to delete task:\n{str(e)}")

    def open_file_in_explorer(self, file_path):
        abs_path = os.path.abspath(file_path)
        folder = os.path.dirname(abs_path)
        if os.name == 'nt':
            os.startfile(folder)
        elif os.name == 'posix':
            os.system(f'xdg-open "{folder}"')
        else:
            webbrowser.open(f'file://{folder}')

    def _copy_to_history_folder(self, task_name, file_paths, subfolder):
        dest_dir = os.path.join(task_name, subfolder)
        os.makedirs(dest_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        for file in file_paths:
            if os.path.isfile(file):
                filename = os.path.basename(file)
                dest_file = os.path.join(dest_dir, f"{timestamp}_{filename}")
                shutil.copy(file, dest_file)

    def open_task_subfolder(self, task_name, subfolder):
        path = os.path.abspath(os.path.join(task_name, subfolder))
        if not os.path.exists(path):
            os.makedirs(path)
        if os.name == 'nt':
            os.startfile(path)
        elif os.name == 'posix':
            os.system(f'xdg-open "{path}"')
        else:
            webbrowser.open(f'file://{path}')



