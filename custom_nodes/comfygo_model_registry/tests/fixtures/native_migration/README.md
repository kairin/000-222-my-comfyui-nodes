# Native migration test fixtures

Every file in this folder is synthetic. A person wrote each file by hand for a test.

A fixture must not contain:

- A real workflow, or a copy of part of one.
- A workflow file name.
- Prompt text.
- A model file name.
- A LoRA name.
- A host name or address.
- A machine-local path.
- An account name or a key.

Node ids, link ids and text values are made up. Keep them short.

Two test files use this folder: `test_native_record.py` and `test_workflow_migrate.py`.
