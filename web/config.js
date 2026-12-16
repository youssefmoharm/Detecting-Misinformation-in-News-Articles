// Set `api` to a server that implements POST /api/analyze (see space/app.py)
// to use the RoBERTa hybrid model instead of the in-browser model.
// Leave it null to run everything client-side.
window.SECOND_READ = window.SECOND_READ || { api: null };
