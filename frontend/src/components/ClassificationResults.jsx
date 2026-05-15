import { Chip, Paper, Stack, Typography } from "@mui/material";

export default function ClassificationResults({
  title = "Classification",
  probabilities,
  predictedLabels,
  confidenceScores,
  predictedClass,
  confidence,
}) {
  if (!probabilities) return null;

  const sorted = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
  const labels =
    predictedLabels?.length > 0
      ? predictedLabels
      : predictedClass
        ? [predictedClass]
        : [];

  return (
    <Paper sx={{ p: 2 }}>
      <Typography variant="h6" gutterBottom>
        {title}
      </Typography>
      {predictedClass && confidence != null && (
        <Typography variant="body2" color="primary" sx={{ mb: 1 }}>
          Top prediction: {predictedClass} ({(confidence * 100).toFixed(1)}%)
        </Typography>
      )}
      <Stack direction="row" flexWrap="wrap" gap={1} sx={{ mb: 2 }}>
        {labels.map((label) => (
          <Chip key={label} label={label} color="primary" />
        ))}
        {!labels.length && <Typography color="text.secondary">No label above threshold</Typography>}
      </Stack>
      {sorted.slice(0, 8).map(([label, prob]) => (
        <Typography key={label} variant="body2">
          {label}: {(prob * 100).toFixed(1)}% (conf: {((confidenceScores?.[label] ?? prob) * 100).toFixed(1)}%)
        </Typography>
      ))}
    </Paper>
  );
}
