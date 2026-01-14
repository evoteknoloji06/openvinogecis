# EvoSmart LPR Backend - Entry Point
# Bu dosya main.py'yi import eder

from main import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
