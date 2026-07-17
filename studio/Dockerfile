FROM python:3.11-slim

WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/
COPY prompts/ ./prompts/

# Create data directory for persistent storage
RUN mkdir -p /data

# Expose the application port
EXPOSE 8055

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8055"]
