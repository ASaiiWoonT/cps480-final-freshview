# Running FreshView on another computer

Clone the shared GitHub repository and check out the branch containing the final integration. Follow the [Python 3.12 setup steps](../README.md) for Windows or Linux. Each teammate can run the app on CPU using the weights shipped in Git.

From the project root in PowerShell, these commands use the project environment directly.

```powershell
.\.venv\Scripts\python.exe demo/run_demo.py --device cpu demo/examples/kinnaur/apple1_1.jpg
.\.venv\Scripts\python.exe demo/run_demo.py --device cpu
.\.venv\Scripts\python.exe demo/run_demo.py --device cpu demo/examples/spoiled_eggplant.jpg
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The first image selects one panel from a wide exposure strip. The three-view example returns uncertain. The vegetable example should identify eggplant and return visible spoilage. For new development, create your own branch from the reviewed integration point. [Working agreement](../CONTRIBUTING.md) · [Per-view interface](interface_contract.md)
