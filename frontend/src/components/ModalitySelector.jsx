import { FormControl, InputLabel, MenuItem, Select } from "@mui/material";

export const MODALITIES = {
  chest: { value: "chest", label: "Chest X-ray (NIH 14 diseases)" },
  mri: { value: "mri", label: "Brain MRI (tumor type)" },
  covid: { value: "covid", label: "COVID-19 radiography" },
};

export default function ModalitySelector({ value, onChange, disabled }) {
  return (
    <FormControl fullWidth disabled={disabled}>
      <InputLabel id="modality-label">Imaging modality</InputLabel>
      <Select
        labelId="modality-label"
        value={value}
        label="Imaging modality"
        onChange={(e) => onChange(e.target.value)}
      >
        {Object.values(MODALITIES).map((m) => (
          <MenuItem key={m.value} value={m.value}>
            {m.label}
          </MenuItem>
        ))}
      </Select>
    </FormControl>
  );
}
