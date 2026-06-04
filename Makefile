.PHONY: app sniffer train-ran clear-db

# Run the unified Streamlit Dashboard
app:
	streamlit run app.py

# Run the Traffic Classifier backend sniffer
sniffer:
	cd traffic_classifier && python main.py

# Train the LTE RAN model
train-ran:
	cd anomaly_detection_RAN && python trainer.py

# Clear the Traffic Classifier SQLite database
clear-db:
	python -c "import sqlite3; conn = sqlite3.connect('traffic_classifier/flows.db'); conn.execute('DELETE FROM flows'); conn.execute('DELETE FROM alerts'); conn.commit(); conn.close(); print('Database cleared.')"
