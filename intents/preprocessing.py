import re

def clean_transcript(text: str) -> str:
    """
    Cleans disfluencies, filler words, and stutters from speech transcripts.
    
    1. Removes disfluent 'like' when adjacent to hesitation or filler words.
    2. Removes hesitation words ('um', 'uh', etc.) and standalone filler words.
    3. Collapses stutters (consecutive repeated words).
    4. Cleans up extra whitespace.
    """
    if not text:
        return ""

    # Primary hesitation and common speech filler words
    hesitations = r"um|uh|uhh|uhhh|umm|hmm|er|ah"
    fillers = r"okay|so|well|just|actually|alright"
    all_fillers = rf"{hesitations}|{fillers}"

    # 1. Clean disfluent 'like' (only when adjacent to other filler/hesitation words,
    # optionally separated by spaces/punctuation/commas).
    # This prevents removing 'like' when used as a verb (e.g., "I like this app").
    like_filler_pattern = re.compile(
        rf"\b(?:{all_fillers})\b[\s,]*\blike\b|\blike\b[\s,]*\b(?:{all_fillers})\b",
        re.IGNORECASE
    )
    text = like_filler_pattern.sub("", text)

    # 2. Remove standalone hesitation and filler words anywhere in the sentence.
    standalone_fillers_pattern = re.compile(
        rf"\b(?:{all_fillers})\b",
        re.IGNORECASE
    )
    text = standalone_fillers_pattern.sub("", text)

    # 3. Collapse repeated stutters (e.g., "the the task" -> "the task", "I I need" -> "I need")
    # This regex matches any word, followed by whitespace/punctuation and the same word repeated.
    stutter_pattern = re.compile(r"\b(\w+)(?:\s+\1\b)+", re.IGNORECASE)
    text = stutter_pattern.sub(r"\1", text)

    # 4. Collapse extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text

if __name__ == "__main__":
    test_cases = [
        ("okay so uhhh what are my tasks", "what are my tasks"),
        ("um can you open chrome", "can you open chrome"),
        ("the the task is done", "the task is done"),
        ("I like this app", "I like this app"),
        ("can you like open chrome", "can you like open chrome"),
        ("um like what is the news", "what is the news"),
        ("well uh I I need to complete complete the the task", "I need to complete the task"),
    ]

    print("=== Testing clean_transcript ===")
    all_passed = True
    for original, expected in test_cases:
        cleaned = clean_transcript(original)
        passed = cleaned == expected
        status = "[PASS]" if passed else "[FAIL]"
        if not passed:
            all_passed = False
        print(f"{status} '{original}' -> '{cleaned}' (expected: '{expected}')")
        
    print(f"\nResult: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
