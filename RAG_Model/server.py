import os
import json
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingTCPServer
from email.parser import BytesParser

from rag_engine import MicroRAGEngine
from logger import MicroRAGLogger

# Initialize engines
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

rag_engine = MicroRAGEngine()
rag_logger = MicroRAGLogger()

class MicroRAGRequestHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        # Support CORS for local development
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        parsed_path = urllib.parse.urlparse(self.path)
        path = parsed_path.path

        # 1. Serve REST API endpoints
        if path == "/api/metrics":
            summary = rag_logger.get_metrics_summary()
            db_stats = rag_engine.get_stats()
            summary.update(db_stats)
            self._send_json(200, summary)
            return

        elif path == "/api/experiments":
            experiments = rag_logger.get_experiments()
            self._send_json(200, {"experiments": experiments})
            return

        elif path == "/api/queries":
            queries = rag_logger.get_query_logs()
            self._send_json(200, {"queries": queries})
            return

        # 2. Serve Static Frontend files
        if path == "/" or path == "/index.html":
            self._serve_static_file("static/index.html", "text/html")
        elif path.startswith("/static/"):
            # Strip leading slash
            relative_path = path.lstrip("/")
            # Determine content type
            content_type = "text/plain"
            if path.endswith(".html"):
                content_type = "text/html"
            elif path.endswith(".css"):
                content_type = "text/css"
            elif path.endswith(".js"):
                content_type = "application/javascript"
            elif path.endswith(".png"):
                content_type = "image/png"
            elif path.endswith(".svg"):
                content_type = "image/svg+xml"
            self._serve_static_file(relative_path, content_type)
        else:
            self._send_json(404, {"error": "Not Found"})

    def do_POST(self):
        parsed_path = urllib.parse.urlparse(self.path)
        path = parsed_path.path

        # Read content length
        content_length = int(self.headers.get('Content-Length', 0))

        if path == "/api/ingest":
            # Ingest is multipart/form-data upload
            content_type_header = self.headers.get('Content-Type', '')
            if not content_type_header.startswith('multipart/form-data'):
                self._send_json(400, {"error": "Content-Type must be multipart/form-data"})
                return

            # Parse multipart using email.parser (compatible with Python 3.13+)
            headers_str = f"Content-Type: {content_type_header}\r\n\r\n"
            body = self.rfile.read(content_length)
            
            # Combine headers and body to parse as MIME message
            msg = BytesParser().parsebytes(headers_str.encode('utf-8') + body)
            
            uploaded_filename = None
            uploaded_file_path = None
            chunk_size = 500
            chunk_overlap = 100

            for part in msg.walk():
                # Extract parameters
                disp = part.get_header('Content-Disposition', '')
                if not disp:
                    continue
                
                # Check for form fields
                name_param = part.get_param('name', header='Content-Disposition')
                if name_param == 'chunk_size':
                    try:
                        chunk_size = int(part.get_payload(decode=True).strip())
                    except ValueError:
                        pass
                elif name_param == 'chunk_overlap':
                    try:
                        chunk_overlap = int(part.get_payload(decode=True).strip())
                    except ValueError:
                        pass
                elif part.get_filename():
                    # This is the file attachment
                    uploaded_filename = part.get_filename()
                    file_payload = part.get_payload(decode=True)
                    
                    uploaded_file_path = os.path.join(UPLOAD_DIR, uploaded_filename)
                    with open(uploaded_file_path, "wb") as f:
                        f.write(file_payload)

            if not uploaded_file_path or not os.path.exists(uploaded_file_path):
                self._send_json(400, {"error": "No file uploaded"})
                return

            try:
                # Ingest document
                ingest_res = rag_engine.ingest_file(uploaded_file_path, chunk_size, chunk_overlap)
                
                # Log MLOps experiment
                rag_logger.log_ingest_run(
                    filename=ingest_res["filename"],
                    chunks_count=ingest_res["chunks_count"],
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    latency_seconds=ingest_res["latency_seconds"]
                )
                
                # Cleanup uploaded file
                if os.path.exists(uploaded_file_path):
                    os.remove(uploaded_file_path)

                self._send_json(200, {
                    "success": True, 
                    "filename": ingest_res["filename"],
                    "chunks_count": ingest_res["chunks_count"],
                    "latency_seconds": ingest_res["latency_seconds"]
                })
            except Exception as e:
                # Cleanup file on failure
                if uploaded_file_path and os.path.exists(uploaded_file_path):
                    os.remove(uploaded_file_path)
                self._send_json(500, {"error": f"Ingestion failed: {str(e)}"})

        elif path == "/api/query":
            # Query is JSON body
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body.decode('utf-8'))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON"})
                return

            query_text = data.get("query", "")
            top_k = int(data.get("top_k", 3))

            if not query_text.strip():
                self._send_json(400, {"error": "Query cannot be empty"})
                return

            try:
                # Run RAG query
                result = rag_engine.query(query_text, top_k=top_k)
                
                # Log MLOps evaluation run
                logged_query = rag_logger.log_query(
                    query_text=query_text,
                    answer=result["answer"],
                    retrieved_sources=result["search_results"],
                    latency_breakdown=result["latency"],
                    top_k=top_k
                )

                response_data = {
                    "query_id": logged_query["query_id"],
                    "answer": result["answer"],
                    "search_results": result["search_results"],
                    "latency": result["latency"]
                }
                self._send_json(200, response_data)
            except Exception as e:
                self._send_json(500, {"error": f"Query execution failed: {str(e)}"})

        elif path == "/api/feedback":
            # Feedback is JSON body
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body.decode('utf-8'))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON"})
                return

            query_id = data.get("query_id")
            feedback = data.get("feedback")  # "up" or "down"

            if not query_id or feedback not in ["up", "down"]:
                self._send_json(400, {"error": "Invalid feedback parameters"})
                return

            success = rag_logger.update_feedback(query_id, feedback)
            self._send_json(200, {"success": success})

        elif path == "/api/clear":
            try:
                rag_engine.clear()
                self._send_json(200, {"success": True})
            except Exception as e:
                self._send_json(500, {"error": str(e)})
        else:
            self._send_json(404, {"error": "Not Found"})

    def _send_json(self, status, data):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))

    def _serve_static_file(self, file_path, content_type):
        if not os.path.exists(file_path):
            self._send_json(404, {"error": f"File {file_path} not found"})
            return

        try:
            with open(file_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', len(content))
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self._send_json(500, {"error": f"Failed to serve file: {str(e)}"})

class ThreadingHTTPServer(ThreadingTCPServer):
    allow_reuse_address = True

def run(port=8000):
    server_address = ('127.0.0.1', port)
    # Using custom ThreadingTCPServer to handle concurrency
    class ThreadedHTTPServer(ThreadingTCPServer):
        allow_reuse_address = True
        def __init__(self, server_address, RequestHandlerClass):
            super().__init__(server_address, RequestHandlerClass)
            
    threaded_httpd = ThreadedHTTPServer(server_address, MicroRAGRequestHandler)
    print(f"Starting MicroRAG MLOps Server on port {port}...")
    try:
        threaded_httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        threaded_httpd.server_close()
        print("Server stopped.")

if __name__ == '__main__':
    import sys
    port = 8000
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    run(port)
