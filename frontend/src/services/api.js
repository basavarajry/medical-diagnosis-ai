import axios from "axios";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

const client = axios.create({
  baseURL: API_BASE,
  timeout: 120000,
});

export const predictXray = (file, userId = "web-user") =>
  client.post("/predict/xray", formData(file), {
    headers: { "X-User-Id": userId, "Content-Type": "multipart/form-data" },
  });

export const predictMri = (file, userId = "web-user") =>
  client.post("/predict/mri", formData(file), {
    headers: { "X-User-Id": userId, "Content-Type": "multipart/form-data" },
  });

export const predictCovid = (file, userId = "web-user") =>
  client.post("/predict/covid", formData(file), {
    headers: { "X-User-Id": userId, "Content-Type": "multipart/form-data" },
  });

export const segmentImage = (file, userId = "web-user") =>
  client.post("/segment", formData(file), {
    headers: { "X-User-Id": userId, "Content-Type": "multipart/form-data" },
  });

export const generateReport = (file, userId = "web-user") =>
  client.post("/generate_report", formData(file), {
    headers: { "X-User-Id": userId, "Content-Type": "multipart/form-data" },
  });

export const healthCheck = () => client.get("/health");

function formData(file) {
  const fd = new FormData();
  fd.append("file", file);
  return fd;
}

export default client;
