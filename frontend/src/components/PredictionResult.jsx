import React from "react";

function PredictionResult({ prediction }) {
  if (!prediction) {
    return <p>Henüz bir tahmin yapılmadı.</p>;
  }

  const { predicted_class, care_tips } = prediction;

  return (
    <div className="result-card">
      <h3>Tahmin Edilen Çiçek</h3>
      <p className="predicted-class">{predicted_class}</p>

      {care_tips && (
        <div className="care-tips">
          <h4>Bakım Önerileri</h4>
          <p className="care-tips-text">{care_tips}</p>
        </div>
      )}
    </div>
  );
}

export default PredictionResult;

