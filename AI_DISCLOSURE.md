# AI Use Disclosure

**Tool.** The team used Anthropic's Claude, through Claude Code in the terminal and the claude.ai chat.

**What the AI did:**
- helped plan the experiment design;
- wrote and debugged the Python code;
- ran the experiments;
- drafted the text of the report and this README.

**What the team did:**
- Defined the problem, the dataset, the models and the success criteria in the proposal and the midterm report, both written before this phase.
- Directed each phase of the work.
- Reviewed the code and the outputs.
- Checked that the numbers we report match the generated result files.
- Takes responsibility for the final content.

**How the numbers were produced.** Every number in the report and the README comes from code that was actually run (`python -m src.run_all`), and the tables and numbers in the report are generated from the result CSVs. No results were produced by the AI without running code. `src/check_report_numbers.py` verifies that the report text matches the result files.
