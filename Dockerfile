# Base image
FROM python:3.11-slim

# Set work directory
WORKDIR /app

# Copy requirements
COPY REQUIREMENTS.txt .

# Install dependencies
RUN pip install --no-cache-dir -r REQUIREMENTS.txt

# Copy project files
COPY . .

# Expose port for FastAPI
EXPOSE 8000

# Command to run the API
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]