from memory_controller import validate_memory_action

test_cases = [
    {
        "action": "remember",
        "key": "favorite_game",
        "value": "Cricket"
    },
    {
        "action": "delete_everything",
        "key": "personal_data",
        "value": None
    },
    {
        "action": "remember",
        "key": "",
        "value": "Java"
    },
    {
        "action": "update",
        "key": "favorite_language",
        "value": None
    }
]

for result in test_cases:
    print("\nTesting:", result)
    print("Valid:", validate_memory_action(result))