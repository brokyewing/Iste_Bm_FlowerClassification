import React from "react";

function ImageUpload({ onFileChange }) {
  const handleInputChange = (event) => {
    const file = event.target.files?.[0] ?? null;
    onFileChange(file);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    const file = event.dataTransfer.files?.[0] ?? null;
    onFileChange(file);
  };

  const handleDragOver = (event) => {
    event.preventDefault();
  };

  return (
    <div
      className="upload-area"
      onDrop={handleDrop}
      onDragOver={handleDragOver}
    >
      <p>Dosyayı buraya sürükleyip bırakın veya aşağıdan seçin.</p>
      <input
        type="file"
        accept="image/*"
        onChange={handleInputChange}
      />
    </div>
  );
}

export default ImageUpload;

