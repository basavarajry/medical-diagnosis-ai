import { useState } from "react";
import { Alert, Box, Button, Grid, Stack } from "@mui/material";
import ImageUploader from "../components/ImageUploader";
import ModalitySelector from "../components/ModalitySelector";
import ClassificationResults from "../components/ClassificationResults";
import GradCAMHeatmap from "../components/GradCAMHeatmap";
import SegmentationViewer from "../components/SegmentationViewer";
import ReportViewer from "../components/ReportViewer";
import LoadingSpinner from "../components/LoadingSpinner";
import { predictXray, predictMri, predictCovid, segmentImage, generateReport } from "../services/api";

const MODALITY_TITLES = {
  chest: "Chest X-ray classification (14 diseases)",
  mri: "Brain MRI — tumor type",
  covid: "COVID-19 radiography",
};

function predictByModality(modality, file) {
  if (modality === "mri") return predictMri(file);
  if (modality === "covid") return predictCovid(file);
  return predictXray(file);
}

export default function Dashboard() {
  const [modality, setModality] = useState("mri");
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [classification, setClassification] = useState(null);
  const [segment, setSegment] = useState(null);
  const [report, setReport] = useState(null);

  const runAnalysis = async () => {
    if (!file) {
      setError("Please select an image first.");
      return;
    }
    setLoading(true);
    setError("");
    setClassification(null);
    setSegment(null);
    setReport(null);

    const showChestExtras = modality === "chest";

    try {
      const tasks = [predictByModality(modality, file)];
      if (showChestExtras) {
        tasks.push(segmentImage(file), generateReport(file));
      }

      const results = await Promise.allSettled(tasks);
      const clsRes = results[0];
      if (clsRes.status === "fulfilled") {
        setClassification(clsRes.value.data);
      } else {
        setError(clsRes.reason?.response?.data?.detail || clsRes.reason?.message || "Classification failed");
      }
      if (showChestExtras && results[1]?.status === "fulfilled") {
        setSegment(results[1].value.data);
      }
      if (showChestExtras && results[2]?.status === "fulfilled") {
        setReport(results[2].value.data);
      }
    } catch (err) {
      setError(err.response?.data?.detail || err.message || "Request failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <Box>
      <Stack spacing={3}>
        <ModalitySelector value={modality} onChange={setModality} disabled={loading} />
        <ImageUploader file={file} onFileChange={setFile} disabled={loading} />
        <Button variant="contained" size="large" onClick={runAnalysis} disabled={loading || !file}>
          Run analysis
        </Button>
        {modality !== "chest" && (
          <Alert severity="info">
            MRI and COVID modes run classification + Grad-CAM. Segmentation and radiology reports are available
            for chest X-ray (NIH) mode only.
          </Alert>
        )}
        {error && <Alert severity="error">{error}</Alert>}
        {loading && <LoadingSpinner message={`Running ${modality} analysis...`} />}
        <Grid container spacing={3}>
          <Grid item xs={12} md={6}>
            <ClassificationResults
              title={MODALITY_TITLES[modality]}
              probabilities={classification?.probabilities}
              predictedLabels={classification?.predicted_labels}
              confidenceScores={classification?.confidence_scores}
              predictedClass={classification?.predicted_class}
              confidence={classification?.confidence}
            />
          </Grid>
          <Grid item xs={12} md={6}>
            <GradCAMHeatmap base64={classification?.gradcam_heatmap} />
          </Grid>
          {modality === "chest" && (
            <>
              <Grid item xs={12}>
                <SegmentationViewer
                  overlayImage={segment?.overlay_image}
                  segmentationMask={segment?.segmentation_mask}
                  diceConfidence={segment?.dice_confidence}
                />
              </Grid>
              <Grid item xs={12}>
                <ReportViewer
                  findings={report?.findings}
                  impression={report?.impression}
                  reportText={report?.report_text}
                />
              </Grid>
            </>
          )}
        </Grid>
      </Stack>
    </Box>
  );
}
