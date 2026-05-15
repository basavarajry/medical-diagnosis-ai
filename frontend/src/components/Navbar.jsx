import { AppBar, Toolbar, Typography } from "@mui/material";
import LocalHospitalIcon from "@mui/icons-material/LocalHospital";

export default function Navbar() {
  return (
    <AppBar position="static" elevation={1}>
      <Toolbar>
        <LocalHospitalIcon sx={{ mr: 1 }} />
        <Typography variant="h6" component="div">
          Medical Diagnosis AI
        </Typography>
      </Toolbar>
    </AppBar>
  );
}
