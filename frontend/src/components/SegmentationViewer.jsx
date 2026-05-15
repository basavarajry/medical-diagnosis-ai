import { Box, Grid, Paper, Typography } from "@mui/material";

function ImagePanel({ title, base64 }) {
  if (!base64) return null;
  return (
    <Grid item xs={12} md={6}>
      <Typography variant="subtitle2" gutterBottom>
        {title}
      </Typography>
      <Box
        component="img"
        src={`data:image/png;base64,${base64}`}
        alt={title}
        sx={{ width: "100%", borderRadius: 1, border: "1px solid #ddd" }}
      />
    </Grid>
  );
}

export default function SegmentationViewer({ overlayImage, segmentationMask, diceConfidence }) {
  if (!overlayImage && !segmentationMask) return null;

  return (
    <Paper sx={{ p: 2 }}>
      <Typography variant="h6" gutterBottom>
        Segmentation
      </Typography>
      {diceConfidence != null && (
        <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
          Segmentation score: {(diceConfidence * 100).toFixed(1)}% (demo until segmenter is trained)
        </Typography>
      )}
      <Grid container spacing={2}>
        <ImagePanel title="Mask" base64={segmentationMask} />
        <ImagePanel title="Overlay" base64={overlayImage} />
      </Grid>
    </Paper>
  );
}
