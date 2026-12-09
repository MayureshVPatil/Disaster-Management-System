# Launch FastAPI backend and React Vite dev server locally on Windows
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "Starting Geospatial AI Disaster Damage Assessment backend on http://127.0.0.1:8000 ..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; `$env:PYTHONPATH='.'; .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"

Write-Host "Starting React GIS dashboard on http://localhost:5173 ..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\frontend'; npm run dev"
