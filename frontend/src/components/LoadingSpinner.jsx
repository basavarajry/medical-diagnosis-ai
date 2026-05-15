import { Box, CircularProgress, Typography } from "@mui/material";

export default function LoadingSpinner({ message = "Processing..." }) {
  return (
    <Box sx={{ display: "flex", flexDirection: "column", alignItems: "center", py: 4 }}>
      <CircularProgress />
      <Typography sx={{ mt: 2 }} color="text.secondary">
        {message}
      </Typography>
    </Box>
  );
}
