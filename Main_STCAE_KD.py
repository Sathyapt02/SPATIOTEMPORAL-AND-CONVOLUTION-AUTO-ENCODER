import tkinter as tk
from tkinter import filedialog, messagebox
import subprocess
import os
import sys

def run_script(script_name, needs_dataset=False):
    try:
        if needs_dataset and not os.path.exists("selected_dataset.txt"):
            messagebox.showwarning("Dataset Missing", "Please select dataset first!")
            return

        script_path = os.path.join(os.getcwd(), script_name + ".py")

        if not os.path.exists(script_path):
            messagebox.showerror("Error", f"{script_name}.py not found!")
            return

        subprocess.Popen([sys.executable, script_path])

    except Exception as e:
        messagebox.showerror("Execution Error", str(e))

def Adverse_Condition_Dataset():
    import tkinter as tk
    from tkinter import filedialog, messagebox

    def choose_directory():
        root = tk.Tk()
        root.withdraw()  # Hide main window

        folder_path = filedialog.askdirectory(title="Select Dataset Folder", initialdir=os.getcwd())

        if folder_path:
            with open("selected_dataset.txt", "w") as f:
                f.write(folder_path)

            messagebox.showinfo("Success", "Dataset Folder Loaded Successfully!")
            return folder_path
        else:
            messagebox.showwarning("Warning", "No folder selected.")
            return None

    if __name__ == "__main__":
        selected_path = choose_directory()
        print("Selected Folder:", selected_path)

def Data_Acquasim(): run_script("image_data_collection", True)
def Image_Preprocessing(): run_script("Preprocessing", True)
def Prediction(): run_script("Knowledge_Distillation_adversarial_weather_perturbation", True)


def PSNR(): run_script("PSNR")
def FPR(): run_script("False_Positive_Rate")
def PR(): run_script("Precision")
def RC(): run_script("Recall")
def ACC(): run_script("Accuracy")

def on_enter(e, color):
    e.widget['background'] = color

def on_leave(e, color):
    e.widget['background'] = color

root = tk.Tk()
root.title("SPATIOTEMPORAL AND CONVOLUTION AUTO ENCODER ")
root.geometry("1366x768")
root.configure(bg="#0B1120")

TITLE_FONT = ("Segoe UI", 22, "bold")
SUB_FONT   = ("Segoe UI", 13)
BTN_FONT   = ("Segoe UI", 11, "bold")

header = tk.Frame(root, bg="#111827", pady=25)
header.pack(fill="x")

tk.Label(header,text="SPATIOTEMPORAL AND CONVOLUTION AUTO ENCODER WITH KNOWLEDGE DISTILLATION ",bg="#111827",fg="#22D3EE",font=TITLE_FONT).pack()

tk.Label(
    header,
    text="FOR ADVERSARIAL WEATHER PREDICTION",
    bg="#111827",
    fg="#A5F3FC",
    font=TITLE_FONT
).pack(pady=5)

content = tk.Frame(root, bg="#0B1120")
content.pack(expand=True, fill="both")

left_frame = tk.Frame(content, bg="#1E1B4B", bd=0, padx=40, pady=40)
left_frame.pack(side="left", expand=True, padx=60, pady=40)

right_frame = tk.Frame(content, bg="#3F1D1D", bd=0, padx=40, pady=40)
right_frame.pack(side="right", expand=True, padx=60, pady=40)

left_buttons = [
    ("Adverse Condition Dataset", Adverse_Condition_Dataset),
    ("Data Acquasim", Data_Acquasim),
    ("Image Preprocessing", Image_Preprocessing),
    ("Robust Adversarial weather Prediction",Prediction)
]

for text, cmd in left_buttons:
    btn = tk.Button(
        left_frame,
        text=text,
        command=cmd,
        font=BTN_FONT,
        bg="#6366F1",
        fg="white",
        activebackground="#818CF8",
        relief="flat",
        width=35,
        pady=10,
        cursor="hand2"
    )
    btn.pack(pady=12)

    btn.bind("<Enter>", lambda e: e.widget.config(bg="#818CF8"))
    btn.bind("<Leave>", lambda e: e.widget.config(bg="#6366F1"))

tk.Label(
    right_frame,
    text="Performance Metrics",
    bg="#3F1D1D",
    fg="#FB923C",
    font=("Segoe UI", 11, "bold")
).pack(pady=(0, 20))

right_buttons = [
    ("PSNR", PSNR),
    ("False Positive Rate", FPR),
    ("Precision", PR),
    ("Recall", RC),
    ("Accuracy",ACC)
]

for text, cmd in right_buttons:
    btn = tk.Button(
        right_frame,
        text=text,
        command=cmd,
        font=(BTN_FONT,11, "bold"),
        bg="#F97316",
        fg="white",
        activebackground="#FB923C",
        relief="flat",
        width=30,
        height=1,
        pady=8,
        cursor="hand2"
    )
    btn.pack(pady=9,anchor="center")

    btn.bind("<Enter>", lambda e: e.widget.config(bg="#FB923C"))
    btn.bind("<Leave>", lambda e: e.widget.config(bg="#F97316"))

root.mainloop()
