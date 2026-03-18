library(easyNNR)

# ============================================================
# 1. Path to Saved Model
# ============================================================

model_path <- "/Users/ameertamoorkhan/Documents/Myfiles/Programming/R/results/wine_red/models/model_architecture.rds"

cat("Loading model from:\n", model_path, "\n\n")

# ============================================================
# 2. Load easyNNR Model
# ============================================================

model_loaded <- load_easyNNR_model(model_path)

cat("\nModel successfully loaded!\n")

# ============================================================
# 3. Load raw wine dataset for testing
# ============================================================

wine_red <- read.csv(
  "/Users/ameertamoorkhan/Documents/Myfiles/Programming/R/data/winequality-red.csv",
  sep = ";"
)

wine_red <- wine_red[wine_red$quality >= 3 & wine_red$quality <= 8, ]

# ============================================================
# 4. Make predictions on first 10 samples
# ============================================================

sample_rows <- wine_red[1:10, ]
pred <- easy_predict(model_loaded, sample_rows)

results <- data.frame(
  Actual = sample_rows$quality,
  Predicted = round(pred, 3),
  Error = round(pred - sample_rows$quality, 3)
)

print(results)

# Save prediction output
write.csv(
  results,
  "/Users/ameertamoorkhan/Documents/Myfiles/Programming/R/results/wine_red/loaded_model_predictions.csv",
  row.names = FALSE
)

cat("\nPredictions saved successfully.\n")
