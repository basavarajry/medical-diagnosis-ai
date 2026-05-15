import { Paper, Typography } from "@mui/material";

export default function ReportViewer({ findings, impression, reportText }) {
  if (!reportText && !findings) return null;

  return (
    <Paper sx={{ p: 2 }}>
      <Typography variant="h6" gutterBottom>
        Generated Report
      </Typography>
      <Typography variant="subtitle2" color="primary">
        Findings
      </Typography>
      <Typography variant="body1" paragraph>
        {findings || "—"}
      </Typography>
      <Typography variant="subtitle2" color="primary">
        Impression
      </Typography>
      <Typography variant="body1" paragraph>
        {impression || "—"}
      </Typography>
      {reportText && (
        <>
          <Typography variant="subtitle2" color="text.secondary">
            Full text
          </Typography>
          <Typography variant="body2" sx={{ whiteSpace: "pre-wrap" }}>
            {reportText}
          </Typography>
        </>
      )}
    </Paper>
  );
}
