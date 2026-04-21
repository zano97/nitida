# Spectra License Generator

Offline GUI tool for **you** (the vendor) to generate signed license files.
Do not distribute it to customers — it contains the private key used to
sign product licenses.

## Initial setup (once)

```bash
cd license_tool
python3 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Generate the Ed25519 keypair
python setup_keys.py
```

The command prints the public key: **copy and paste it** in place of the
placeholder in `backend/licensing/public_key.py` of the Spectra repo.

> ⚠️ The private key (`keys/private.pem`) must stay **only** on this machine.
> If you lose it you cannot issue valid licenses anymore and must rotate the
> public key in a new client release.
> **Back it up offline** immediately (USB in a safe, password manager, etc.).

## Daily use

```bash
cd license_tool
source .venv/bin/activate
python main.py
```

In the window:
1. Drag the `spectra_activation_request.json` file the customer sent you
   (or use File → Open request).
2. Customer fields and the machine fingerprint auto-populate.
3. Pick **Valid from** / **Valid until** (defaults: today → +1 year).
4. Set **Max PCs** (default: 1).
5. Click **Generate License** → choose where to save the `.lic` to send.
6. Email the file back to the customer.

Every issued license is appended to `customers.json` (viewable via
*File → Show license history*).

## Optional standalone build

To get a double-click `.app` (macOS) / `.exe` (Windows):

```bash
# macOS
pip install nuitka
python -m nuitka --standalone --macos-create-app-bundle \
  --enable-plugin=pyqt6 --include-package=cryptography \
  --macos-app-name="Spectra License Generator" \
  main.py
```

The resulting app bundles the private key — **do not share it.**
