import React, { useState } from "react";
import { uploadImageForPrediction } from "./api/client.js";
import ImageUpload from "./components/ImageUpload.jsx";
import PredictionResult from "./components/PredictionResult.jsx";

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleFileChange = (file) => {
    setSelectedFile(file);
    setPrediction(null);
    setError("");

    if (file) {
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);
    } else {
      setPreviewUrl(null);
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setError("Lütfen önce bir görüntü seçin.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const result = await uploadImageForPrediction(selectedFile);
      console.log("[DEBUG] API Response:", result);
      console.log("[DEBUG] care_tips var mı:", result?.care_tips);
      setPrediction(result);
    } catch (e) {
      console.error("[ERROR] Tahmin hatası:", e);
      setError("Tahmin sırasında bir hata oluştu.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>Flower Classification (ViT-B/16)</h1>
        <p>Bir çiçek fotoğrafı yükleyin, modeli test edin.</p>
      </header>

      <main className="app-main">
        <section className="panel">
          <h2>Görüntü Yükle</h2>
          <ImageUpload onFileChange={handleFileChange} />
          <button className="primary-button" onClick={handlePredict} disabled={loading}>
            {loading ? "Tahmin ediliyor..." : "Tahmin Et"}
          </button>
          {error && <p className="error-text">{error}</p>}
          {previewUrl && (
            <div className="preview-container">
              <p>Seçilen Görüntü:</p>
              <img src={previewUrl} alt="Preview" className="preview-image" />
            </div>
          )}
        </section>

        <section className="panel">
          <h2>Sonuç</h2>
          <PredictionResult prediction={prediction} />
        </section>
      </main>

      <footer className="app-footer">
        <small>Backend: FastAPI · Model: ViT-B/16 · Dataset: Oxford 102 Flowers</small>
      </footer>
    </div>
  );
}

export default App;

