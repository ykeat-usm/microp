import os
from waitress import serve
import parking_system


def main():
    host = os.getenv("HOST", parking_system.FLASK_HOST)
    port = int(os.getenv("PORT", "5000"))
    threads = int(os.getenv("WAITRESS_THREADS", "8"))

    started = parking_system.start_runtime()
    print(
        f"[WAITRESS] runtime_started={started} | "
        f"serving http://{host}:{port} (threads={threads})"
    )
    serve(parking_system.app, host=host, port=port, threads=threads)


if __name__ == "__main__":
    main()
