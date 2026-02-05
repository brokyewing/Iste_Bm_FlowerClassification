import axios from "axios";

// FastAPI backend URL'i – gerekirse .env veya config'e alınabilir
const API_BASE_URL = "http://localhost:8000";

export async function uploadImageForPrediction(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await axios.post(
    `${API_BASE_URL}/predict`,
    formData,
    {
      headers: {
        "Content-Type": "multipart/form-data",
      },
    },
  );

  return response.data;
}

