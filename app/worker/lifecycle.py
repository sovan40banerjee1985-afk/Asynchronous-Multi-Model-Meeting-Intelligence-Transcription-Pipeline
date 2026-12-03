"""
it provides a process-wide shutdown signal that different parts of our worker application can access

its purpose is to tell running tasks that the worker is shutting down and they should stop safely
"""
"""Process-wide worker lifecycle flags (no imports, so anything may use it)."""

import threading

# Create a shared shutdown signal.
# Initially, the event is unset (False).
shutdown_event = threading.Event()
