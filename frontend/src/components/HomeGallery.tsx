"use client";
import { useEffect, useState } from "react";
import { Box, Paper, Skeleton, Stack, Typography } from "@mui/material";
import ImageOutlinedIcon from "@mui/icons-material/ImageOutlined";
import { getSamples, techName, type Sample } from "@/lib/api";

export default function HomeGallery() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    let active = true;
    getSamples().then(items => {
      if (active) setSamples(["mono", "poly"].flatMap(tech => {
        const sample = items.find(it => it.cell_type === tech && it.label === 1);
        return sample ? [sample] : [];
      }));
    }).catch(() => {}).finally(() => {if (active) setLoading(false);});
    return () => {active = false;};
  }, []);
  return (
    <Paper sx={{p: {xs: 2, sm: 2.5}, bgcolor: "#203934", color: "#fff", borderRadius: 2}}>
      <Typography variant="h6" sx={{fontSize: 18, mb: 2}}>ELPV image specimens</Typography>
      <Box sx={{display: "grid", gridTemplateColumns: "repeat(2,minmax(0,1fr))", gap: 1.5}}>
        {["mono", "poly"].map(tech => {
          const sample = samples.find(item => item.cell_type === tech);
          return <Box key={tech}>
            {loading ? <Skeleton variant="rounded" sx={{aspectRatio: "1", height: "auto", bgcolor: "#3d534d"}}/> : sample ? (
              <Box component="img" src={sample.image_url} alt={`${techName(sample.cell_type)} ELPV test cell`} sx={{display: "block", width: "100%", aspectRatio: "1", objectFit: "contain", bgcolor: "#0f1715", borderRadius: 0.75}}/>
            ) : <Stack sx={{alignItems:"center",justifyContent:"center",aspectRatio: "1", bgcolor: "#304741", borderRadius: 0.75}}>
              <ImageOutlinedIcon sx={{fontSize: 38, opacity: .7}}/>
              <Typography variant="caption" sx={{mt: 1, textAlign: "center", px: 1}}>Connect local API</Typography>
            </Stack>}
            <Typography variant="body2" sx={{mt: 1, fontWeight: 600}}>{tech === "mono" ? "Monocrystalline" : "Polycrystalline"}</Typography>
            {sample && <Typography variant="caption" sx={{color: "#bdd1c7"}}>{sample.filename}</Typography>}
          </Box>;
        })}
      </Box>
      <Typography variant="body2" sx={{color: "#d1e0d9", mt: 2}}>
        {samples.length ? "Examples from the held-out ELPV test set. Original annotations classify these cells as defective." : "Real electroluminescence images are loaded from your local ELPV dataset."}
      </Typography>
    </Paper>
  );
}
