import threading
from sniffer import Sniffer
from classifier import TrafficClassifier


class EngineManager:  # <--- THIS NAME MUST MATCH THE IMPORT EXACTLY
    def __init__(self):
        self.sniffer = None
        self.thread = None
        self.last_error = None  # stores the last exception message, if any

    def start_capture(self, iface=None, device=None):
        """Starts the sniffing engine in a background thread."""
        if self.thread and self.thread.is_alive():
            return

        self.last_error = None  # reset on each fresh start
        try:
            # Initialize the classifier with model artifacts
            clf = TrafficClassifier()

            # Initialize the Sniffer with the provided interface
            self.sniffer = Sniffer(classifier=clf, iface=iface, device_ip=device)

            # daemon=True ensures the thread dies when the app closes
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        except BaseException as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _run(self):
        """Internal wrapper that catches sniffer errors into last_error."""
        try:
            self.sniffer.start()
            # If start() returns without error, it means scapy_sniff exited silently.
            # This almost always means Npcap permission denial (not running as Admin).
            if not self.last_error:
                self.last_error = (
                    "Capture stopped immediately with no packets captured. "
                    "This usually means Streamlit is NOT running as Administrator. "
                    "Right-click PowerShell → 'Run as administrator', then restart."
                )
        except BaseException as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"

    def stop_capture(self):
        """Signals the sniffer to stop (if it exposes a stop() method)."""
        if self.sniffer and hasattr(self.sniffer, "stop"):
            try:
                self.sniffer.stop()
            except Exception as exc:
                self.last_error = str(exc)

    def is_running(self):
        """Returns True while the capture thread is alive."""
        return self.thread is not None and self.thread.is_alive()

    def get_data(self):
        """Retrieves the thread-safe flow buffer for the UI."""
        if self.sniffer:
            return list(self.sniffer.flow_buffer)
        return []