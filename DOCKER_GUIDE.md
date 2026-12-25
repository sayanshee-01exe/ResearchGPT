# Docker Deployment Guide

Replace all `<placeholders>` with your actual values before running.

---

## Step 1 — Build the image

```bash
docker build -t <your-image-name> .
```

Example:
```bash
docker build -t rag-paper-app .
```

---

## Step 2 — Log in to Docker Hub

```bash
docker login
```

Enter your Docker Hub username and password when prompted.

---

## Step 3 — Tag the image for Docker Hub

```bash
docker tag <your-image-name> <your-dockerhub-username>/<your-image-name>:<tag>
```

Example:
```bash
docker tag rag-paper-app john/rag-paper-app:latest
```

---

## Step 4 — Push to Docker Hub

```bash
docker push <your-dockerhub-username>/<your-image-name>:<tag>
```

Example:
```bash
docker push john/rag-paper-app:latest
```

---

## Step 5 — On EC2: Pull and run the container

SSH into your EC2 instance, then:

```bash
# Pull the image
docker pull <your-dockerhub-username>/<your-image-name>:<tag>

# Run the container
docker run -d \
  -p 8000:8000 \
  -e OPENAI_API_KEY=<your-openai-api-key> \
  -e TAVILY_API_KEY=<your-tavily-api-key> \
  -e QDRANT_URL=<your-qdrant-url> \
  -e QDRANT_API_KEY=<your-qdrant-api-key> \
  --name rag-paper-app \
  <your-dockerhub-username>/<your-image-name>:<tag>
```

The `-d` flag runs the container in the background.

---

## Accessing the app

Open your browser and go to:

```
http://<your-ec2-public-ip>:8000
```

> Make sure port **8000** is open in your EC2 security group inbound rules.

> **For a trial only, not for public use.** This is plain HTTP, so passwords travel unencrypted. Before
> real users: put a TLS reverse proxy in front, close port 8000 to everyone but the proxy, and set the
> client-address settings (README, *Client address*). Login limits count per connecting address; if
> Docker shows the app its own gateway address instead of each client's, everyone shares one limit.
> Check which one your host does. The proxy must also limit slow headers, connections and body size
> (README, *Request limits*), and the container needs about 1.5 GB of free temporary disk for uploads.

---

## Useful commands

```bash
# View running containers
docker ps

# View container logs
docker logs rag-paper-app

# Stop the container
docker stop rag-paper-app

# Remove the container
docker rm rag-paper-app
```
