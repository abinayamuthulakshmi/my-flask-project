# AgriSmart AI — AI-Based Multi-Crop Disease Detection & Smart Farmer Assistance System

## Quick Start (Windows 11 / VS Code / Python 3.13)

1. **Activate the virtual environment & start the server:**
   ```powershell
   cd "c:\xampp\htdocs\AgriSmart AI"
   .\.venv\Scripts\python.exe app.py
   ```
2. Open **http://127.0.0.1:5000** in your browser.
3. **Demo Accounts (for testing):**
   - **Farmer:** `farmer@agrismart.ai` / `Farmer@123`
   - **Admin:** `admin@agrismart.ai` / `Admin@123`

## Training & Enabling Real AI Disease Detection

AgriSmart AI never uses fake or hardcoded predictions.
1. Open [`ai/train_colab.ipynb`](ai/train_colab.ipynb) in **Google Colab** (select **GPU** runtime) or run [`ai/train_model.py`](ai/train_model.py) locally on a crop-wise leaf dataset (e.g., PlantVillage / PlantDoc / Rice Leaf Disease dataset).
2. Download the generated files and place them in `models/`:
   - `models/agrismart_mobilenetv2.keras`
   - `models/class_indices.json`
3. Restart `app.py` and upload/capture leaf photos on `/detect`.

## Switching to XAMPP MySQL (Optional)

By default, `.env` uses zero-config SQLite (`database/agrismart.db`). To use XAMPP MySQL:
1. Start **MySQL** in XAMPP Control Panel (or use your running MySQL 8 service on port 3306).
2. Import [`database/schema_mysql.sql`](database/schema_mysql.sql) in phpMyAdmin or MySQL CLI.
3. Update `.env`:
   ```ini
   DB_BACKEND=mysql
   MYSQL_HOST=127.0.0.1
   MYSQL_PORT=3306
   MYSQL_USER=root
   MYSQL_PASSWORD=your_mysql_password
   MYSQL_DATABASE=agrismart_ai
   ```
4. Restart `app.py` (it will automatically seed crops, diseases, notifications, and demo accounts).

