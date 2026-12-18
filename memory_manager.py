
import json

MEMORY_FILE = "memory/personal.json"


def load_memory():
    with open(MEMORY_FILE, "r") as file:
        return json.load(file)


def save_memory(data):
    with open(MEMORY_FILE, "w") as file:
        json.dump(data, file, indent=4)

def add_memory(key, value):
    data = load_memory()

    if key in data:
        print(f"JARVIS already remembers: {key} = {data[key]}")

        choice = input("Do you want me to replace it? (y/n): ")

        if choice.lower() != "y":
            print("Okay! I'll keep the existing memory.")
            return

    data[key] = value
    save_memory(data)

    print("Memory saved successfully!")

def update_memory(key, value):
    data = load_memory()

    if key not in data:
        print("I don't have that memory yet.")
        return

    print(f"Current value: {data[key]}")

    choice = input("Should I replace it? (y/n): ")

    if choice.lower() == "y":
        data[key] = value
        save_memory(data)
        print("Memory updated!")
    else:
        print("Existing memory preserved.")

def delete_memory(key):
    data = load_memory()

    if key not in data:
        print("I don't have that memory.")
        return

    print(f"I remember: {key} = {data[key]}")

    choice = input("Do you want me to delete it? (yes/no): ")

    if choice.lower() == "yes":
        del data[key]
        save_memory(data)
        print("Memory deleted!")
    else:
        print("Memory preserved.")