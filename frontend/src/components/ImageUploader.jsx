import { Box, Button, Paper, Typography } from "@mui/material";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";

export default function ImageUploader({ file, onFileChange, disabled }) {
  return (
    <Paper sx={{ p: 3, textAlign: "center" }}>
      <Typography variant="subtitle1" gutterBottom>
        Upload medical image (DICOM, PNG, JPG)
      </Typography>
      <Button variant="contained" component="label" startIcon={<CloudUploadIcon />} disabled={disabled}>
        Choose file
        <input
          hidden
          type="file"
          accept=".dcm,.dicom,.png,.jpg,.jpeg"
          onChange={(e) => onFileChange(e.target.files?.[0] || null)}
        />
      </Button>
      {file && (
        <Box sx={{ mt: 2 }}>
          <Typography variant="body2" color="text.secondary">
            {file.name}
          </Typography>
        </Box>
      )}
    </Paper>
  );
}
