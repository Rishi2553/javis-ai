if __name__ == "__main__":
    from memory_manager import load_memory, update_memory

    update_memory("favorite_language", "Java")

    print(load_memory())
