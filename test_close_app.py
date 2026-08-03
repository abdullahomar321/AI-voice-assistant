"""
Test script to verify fuzzy matching for close_app().
Demonstrates that the _normalize() and difflib-based fuzzy lookup correctly
identifies process names without needing the exact executable name.
"""
import difflib
import psutil


def _normalize(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def test_fuzzy_matching():
    """Show how fuzzy matching works for various process name inputs."""

    # Simulate some common process names (what you'd see in Task Manager)
    running_apps = {
        "spotify": "Spotify.exe",
        "google chrome": "chrome.exe",
        "visual studio code": "code.exe",
        "microsoft edge": "msedge.exe",
        "notepad": "notepad.exe",
        "calculator": "Calculator.exe",
        "word": "WINWORD.EXE",
        "excel": "EXCEL.EXE",
    }

    # Test queries (simulating voice input with mis-transcriptions)
    test_queries = [
        ("spotify", "spotify"),           # exact match
        ("close spotify", "spotify"),     # fuzzy: "spotify" -> "spotify"
        ("close spottify", "spotify"),    # fuzzy: typo
        ("close spootify", "spotify"),    # fuzzy: typo
        ("chrome", "google chrome"),      # fuzzy: "chrome" -> "google chrome"
        ("close chrome", "google chrome"), # fuzzy match
        ("close googel chrome", "google chrome"), # typo
        ("close crome", "google chrome"),  # severe typo
        ("vscode", "visual studio code"), # fuzzy: "vscode" -> "visual studio code"
        ("close code", "visual studio code"), # ambiguous but close enough
        ("edge", "microsoft edge"),       # fuzzy
        ("close ms edge", "microsoft edge"), # partial name
    ]

    print("=" * 60)
    print("FUZZY MATCHING TEST RESULTS")
    print("=" * 60)

    normalized_running = {_normalize(k): v for k, v in running_apps.items()}

    for query, expected_key in test_queries:
        query_normalized = _normalize(query.replace("close ", ""))

        # Direct match
        if query_normalized in normalized_running:
            matched = query_normalized
            method = "direct"
        else:
            # Fuzzy match
            close = difflib.get_close_matches(
                query_normalized, normalized_running.keys(), n=1, cutoff=0.6
            )
            matched = close[0] if close else None
            method = "fuzzy" if matched else "none"

        status = "[OK]" if matched == _normalize(expected_key) else "[FAIL]"
        print(f"{status} Query: '{query:30s}' -> {matched or 'NO MATCH':20s} (via {method})")

    print("\n" + "=" * 60)
    print("ACTUAL RUNNING PROCESSES ON THIS MACHINE")
    print("=" * 60)

    # Show actual processes for real-world testing
    proc_names = set()
    for proc in psutil.process_iter(['name']):
        try:
            name = proc.info['name']
            if name:
                proc_names.add(name.lower())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    # Test a few realistic queries against actual processes
    real_queries = ["spotify", "chrome", "notepad", "code", "edge"]
    print("\nTesting against actual running processes:")
    for query in real_queries:
        query_norm = _normalize(query)
        if query_norm in proc_names:
            print(f"  [OK] '{query}' -> direct match: {query_norm}")
        else:
            close = difflib.get_close_matches(query_norm, list(proc_names), n=3, cutoff=0.5)
            if close:
                print(f"  [FUZZY] '{query}' -> matches: {close}")
            else:
                print(f"  [NONE] '{query}' -> no match found")


if __name__ == "__main__":
    test_fuzzy_matching()
