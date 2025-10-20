import secrets
import os

SECRET_FILE = "secret_key.txt"

# Check if the file already exists
if not os.path.exists(SECRET_FILE):
    # Generate a 32-byte hex secret key
    secret_key = secrets.token_hex(32)
    with open(SECRET_FILE, "w") as f:
        f.write(secret_key)
    print(f"Secret key generated and saved to {SECRET_FILE}")
else:
    print(f"{SECRET_FILE} already exists. No new key generated.")
