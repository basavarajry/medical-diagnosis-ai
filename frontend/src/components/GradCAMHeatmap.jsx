import { Box, Paper, Typography } from "@mui/material";

export default function GradCAMHeatmap({ base64 }) {
  if (!base64) return null;
  const src = `data:image/png;base64,${base64}`;

  return (
    <Paper sx={{ p: 2 }}>
      <Typography variant="h6" gutterBottom>
        Grad-CAM Explainability
      </Typography>
      <Box
        component="img"
        src={src}
        alt="Grad-CAM heatmap"
        sx={{ maxWidth: "100%", borderRadius: 1, border: "1px solid #ddd" }}
      />
    </Paper>
  );
}
