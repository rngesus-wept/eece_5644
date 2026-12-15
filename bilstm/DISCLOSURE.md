# AI Disclosure

An LLM was used to directly generate sweep.sh (the script for calling bilstm.py with a bunch
of different flag combinations), collect_results.py (which aggregates metrics from the
bilstm.py output directories) and the ~20 lines of run summary code at the end of
bilstm.py:main(). Everything else was coded by a human, with reference to course-provided
code templates and some LLM guidance for retrieving details from the numpy and torch APIs.
