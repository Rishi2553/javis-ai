
from memory_manager import load_memory, save_memory


def validate_memory_action(result):

    if not isinstance(result, dict):
        print("JARVIS: Invalid AI response.")
        return False

    action = result.get("action")

    action = result.get("action")
    key = result.get("key")
    value = result.get("value")

    # Check whether the action is supported
    if action == "none":
        return False

    if action not in ("remember", "update", "delete"):
        print("JARVIS: Unsupported memory operation.")
        return False

    # Check whether the key is valid
    if not isinstance(key, str) or not key.strip():
        print("JARVIS: Invalid memory key.")
        return False

    key = key.strip()

    if not key.isidentifier() or key != key.lower() or len(key) > 64:
        print("JARVIS: Invalid memory key format.")
        return False

    # Remember and update require a value
    if action in ("remember", "update"):
        if not isinstance(value, str) or not value.strip():
            print("JARVIS: Invalid memory value.")
            return False

    return True


def find_memory_key(key, data):
    """
    Find an existing memory key using case-insensitive matching.
    Also supports common US/UK spelling differences.
    """

    if key in data:
        return key

    normalized_key = key.lower().replace("favourite", "favorite")

    for existing_key in data:

        normalized_existing = (
            existing_key.lower().replace("favourite", "favorite")
        )

        if normalized_key == normalized_existing:
            return existing_key

    return None



def execute_memory_action(result):

    if not validate_memory_action(result):
        return False

    action = result["action"]
    key = result["key"]
    value = result["value"]

    if action == "none":
        return False

    if not key:
        print("JARVIS: I couldn't identify the memory key.")
        return True

    data = load_memory()
    existing_key = find_memory_key(key, data)

    if existing_key:
         key = existing_key

    if action == "remember":

        if key in data:
            print(f"JARVIS: I already remember {key} = {data[key]}")
            choice = input("Should I replace it? (y/n): ")

            if choice.lower() != "y":
                print("JARVIS: Existing memory preserved.")
                return True

        else:
            print(f"JARVIS: I want to remember {key} = {value}")
            choice = input("Should I save this? (y/n): ")

            if choice.lower() != "y":
                print("JARVIS: Okay, I won't save it.")
                return True

        data[key] = value
        save_memory(data)
        print("JARVIS: Memory saved successfully!")
        return True

    elif action == "update":

        if key not in data:
            print("JARVIS: I don't have that memory.")
            return True

        print(f"Current: {key} = {data[key]}")
        print(f"New: {key} = {value}")

        choice = input("Should I update it? (y/n): ")

        if choice.lower() == "y":
            data[key] = value
            save_memory(data)
            print("JARVIS: Memory updated!")
        else:
            print("JARVIS: Update cancelled.")

        return True

    elif action == "delete":

        if key not in data:
            print("JARVIS: I don't have that memory.")
            return True

        print(f"Memory: {key} = {data[key]}")

        choice = input("Should I delete it? (y/n): ")

        if choice.lower() == "y":
            del data[key]
            save_memory(data)
            print("JARVIS: Memory deleted!")
        else:
            print("JARVIS: Deletion cancelled.")

        return True

    print("JARVIS: Unknown memory operation.")
    return True
