# CXR Workstation (research demo, not for clinical use)
    cd backend && pip install -r requirements.txt && uvicorn main:app --reload
    cd frontend && npm install && npm run dev   # http://localhost:5173
Docker: docker build -t cxr . && docker run -p 7860:7860 cxr
No login or rate limit: add them before public use with real images.
