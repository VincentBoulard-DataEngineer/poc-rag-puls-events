"""
Packages installation verification script.
"""


def test_imports():
    """Test all required library imports and display a summary report.

    Returns:
        bool: True if all imports succeeded, False otherwise
    """

    modules = [
        "langchain",
        "langchain_community",
        "langchain_mistralai",
        "langchain_core",
        "langchain_text_splitters",
        "faiss",
        "pandas",
        "requests",
        "dotenv",
        "pytest",
        "tqdm",
        "streamlit",
        "bs4",
        "ragas",
        "openai",
    ]

    results = []

    for module in modules:
        try:
            __import__(module)
            results.append((module, "OK"))
        except ImportError:
            results.append((module, "KO"))

    # Summary report
    print(f"{'Module':<28} {'Status'}")
    print("=" * 35)

    imports_ok = True
    for name, status in results:
        print(f"{name:<28} {status}")
        if status == "KO":
            imports_ok = False

    print("=" * 35)
    print("Environment is ready." if imports_ok else "Fix the errors above.")

    return imports_ok


if __name__ == "__main__":
    test_imports()
