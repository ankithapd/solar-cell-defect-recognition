"use client";
import {useEffect, useRef, useState} from "react";
import {
  Alert, Box, Button, CircularProgress, Container, Divider, FormControl, InputLabel,
  MenuItem, Paper, Select, Stack, Tab, Tabs, Typography,
} from "@mui/material";
import UploadFileOutlinedIcon from "@mui/icons-material/UploadFileOutlined";
import ImageOutlinedIcon from "@mui/icons-material/ImageOutlined";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import PageIntro from "@/components/PageIntro";
import {conditionName, getSamples, messageOf, percent, predict, techName, variantName,
  type Prediction, type PredictionResult, type Sample, type Source, type Variant} from "@/lib/api";

function PredictionPanel({prediction, sample}: {prediction: Prediction; sample?: Sample}) {
  const match = sample ? prediction.predicted_label === sample.label : undefined;
  return (
    <Paper variant="outlined" sx={{p: 2.5}}>
      <Typography variant="h6">{techName(prediction.source)} model</Typography>
      <Typography variant="body2" color="text.secondary">Trained on {prediction.training_samples.toLocaleString()} images · seed {prediction.seed}</Typography>
      <Divider sx={{my: 2}}/>
      <Typography variant="body2" color="text.secondary">Predicted class</Typography>
      <Typography variant="h4" sx={{fontSize: 28, color: prediction.predicted_label ? "error.main" : "success.main", mt: .5}}>
        {conditionName(prediction.predicted_label)}
      </Typography>
      {match !== undefined && <Typography variant="body2" color={match ? "success.main" : "error.main"} sx={{mt: .5}}>{match ? "Matches the dataset label" : "Differs from the dataset label"}</Typography>}
      <Stack direction="row" sx={{mt:2.5,justifyContent:"space-between",alignItems:"baseline"}}>
        <Typography variant="body2">Defect score</Typography>
        <Typography variant="h6" sx={{fontVariantNumeric:"tabular-nums"}}>{percent(prediction.defect_score)}</Typography>
      </Stack>
      <Box sx={{position:"relative", height:12, borderRadius: 1, bgcolor:"#e5e9e4", mt:1.5, mb:1}}>
        <Box sx={{width:percent(prediction.defect_score,3), height:"100%", bgcolor:prediction.predicted_label ? "error.main" : "primary.main", borderRadius:1}}/>
        <Box sx={{position:"absolute", top:-5, bottom:-5, left:percent(prediction.threshold,3), width:2, bgcolor:"#27332f"}}/>
      </Box>
      <Typography color="text.secondary" variant="caption">Decision threshold: {percent(prediction.threshold)} (vertical mark)</Typography>
      <Divider sx={{my:2}}/>
      <Stack direction="row" spacing={2} sx={{justifyContent:"space-between"}}>
        <Typography color="text.secondary" variant="body2">Best epoch</Typography>
        <Typography variant="body2">{prediction.best_epoch}</Typography>
      </Stack>
      <Typography variant="caption" color="text.secondary" sx={{mt:1, display:"block", overflowWrap:"anywhere"}}>{prediction.model_run}</Typography>
    </Paper>
  );
}

export default function InspectionWorkspace({comparison = false}: {comparison?: boolean}) {
  const [mode, setMode] = useState<"upload" | "dataset">("dataset");
  const [samples, setSamples] = useState<Sample[]>([]);
  const [samplesLoading, setSamplesLoading] = useState(true);
  const [samplesError, setSamplesError] = useState("");
  const [sampleId, setSampleId] = useState<number | "">("");
  const [file, setFile] = useState<File>();
  const [previewUrl, setPreviewUrl] = useState("");
  const [source, setSource] = useState<Source>(comparison ? "both" : "mono");
  const [variant, setVariant] = useState<Variant>("main");
  const [seed, setSeed] = useState(42);
  const [result, setResult] = useState<PredictionResult>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let active = true;
    getSamples().then(items => {
      if (active) {
        setSamples(items);
        if (items.length) setSampleId(items[0].id);
      }
    }).catch(err => {if (active) setSamplesError(messageOf(err));})
      .finally(() => {if (active) setSamplesLoading(false);});
    return () => {active = false;};
  }, []);

  useEffect(() => {
    if (!file) {setPreviewUrl(""); return;}
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const selectedSample = samples.find(item => item.id === sampleId);
  const preview = mode === "dataset" ? selectedSample?.image_url : previewUrl;
  const clearResult = () => {setResult(undefined); setError("");};

  const selectFile = (selected?: File) => {
    clearResult();
    if (!selected) return;
    if (!["image/png", "image/jpeg"].includes(selected.type) && !/\.(png|jpe?g)$/i.test(selected.name)) {
      setError("Choose a PNG or JPEG image."); setFile(undefined); return;
    }
    if (selected.size > 8 * 1024 * 1024) {
      setError("The image must be at most 8 MB."); setFile(undefined); return;
    }
    setMode("upload");
    setFile(selected);
  };

  async function runInspection() {
    clearResult();
    setBusy(true);
    try {
      const input = mode === "dataset" ? {sample: selectedSample} : {file};
      setResult(await predict(input, variant, seed, comparison ? "both" : source));
    } catch (err) {
      setError(messageOf(err));
    } finally {setBusy(false);}
  }

  return (
    <Container maxWidth="xl" sx={{py:{xs:4, md:6}}}>
      <PageIntro title={comparison ? "Compare the models" : "Solar cell inspection"}
        description={comparison ? "Run both independently trained CNNs on the same EL image, using each model’s saved normalization and decision threshold." : "Select a held-out ELPV specimen or upload a grayscale electroluminescence image to run a trained defect classifier."}/>
      <Box sx={{display:"grid", gridTemplateColumns:{xs:"1fr", lg:"minmax(0, 0.9fr) minmax(0, 1.1fr)"}, gap:3, alignItems:"start"}}>
        <Stack spacing={2.5}>
          <Paper variant="outlined" sx={{overflow:"hidden"}}>
            <Tabs value={mode} onChange={(_, value) => {if (!busy) {setMode(value); clearResult();}}} variant="fullWidth" sx={{borderBottom:1, borderColor:"divider"}}>
              <Tab value="dataset" label="ELPV samples" disabled={busy}/>
              <Tab value="upload" label="Upload image" disabled={busy}/>
            </Tabs>
            <Box sx={{p:{xs:2, sm:2.5}}}>
              {mode === "dataset" ? (
                <>
                  {samplesError ? <Alert severity="warning">{samplesError} You can still select the upload tab.</Alert> : (
                    <FormControl fullWidth size="small" disabled={samplesLoading || busy || !samples.length}>
                      <InputLabel id="sample-label">Test specimen</InputLabel>
                      <Select labelId="sample-label" label="Test specimen" value={sampleId} onChange={event => {setSampleId(Number(event.target.value)); clearResult();}}>
                        {samples.map(sample => <MenuItem key={sample.id} value={sample.id}>
                          {sample.filename} · {techName(sample.cell_type)} · {conditionName(sample.label)}
                        </MenuItem>)}
                      </Select>
                    </FormControl>
                  )}
                  {samplesLoading && <Typography variant="body2" color="text.secondary" sx={{mt:1}}>Loading held-out images…</Typography>}
                </>
              ) : (
                <Box onDragOver={event => {event.preventDefault(); if (!busy) setDragging(true);}} onDragLeave={() => setDragging(false)}
                  onDrop={event => {event.preventDefault(); setDragging(false); if (!busy) selectFile(event.dataTransfer.files[0]);}}
                  sx={{border:"1px dashed", borderColor:dragging ? "primary.main" : "divider", bgcolor:dragging ? "#e6ede7" : "#f7f8f6", p:3, borderRadius:1, textAlign:"center"}}>
                  <UploadFileOutlinedIcon color="primary" sx={{fontSize:34}}/>
                  <Typography sx={{fontWeight:600, mt:1}}>Drag an EL image here</Typography>
                  <Typography variant="body2" color="text.secondary" sx={{mb:2}}>PNG or JPEG, up to 8 MB</Typography>
                  <input ref={fileInput} type="file" accept="image/png,image/jpeg,.png,.jpg,.jpeg" hidden aria-label="Upload EL image" disabled={busy}
                    onChange={event => {selectFile(event.target.files?.[0]); event.target.value="";}}/>
                  <Button variant="outlined" disabled={busy} onClick={() => fileInput.current?.click()}>Browse files</Button>
                  {file && <Typography variant="body2" sx={{mt:1, overflowWrap:"anywhere"}}>{file.name}</Typography>}
                </Box>
              )}
              <Box sx={{mt:2, minHeight:240, bgcolor:"#e8ece8", borderRadius:1, display:"grid", placeItems:"center", overflow:"hidden", p:1}}>
                {preview ? <Box component="img" src={preview} alt="Selected solar cell image" sx={{width:"100%", maxWidth:340, maxHeight:340, aspectRatio:"1", objectFit:"contain", bgcolor:"#1b2420", display:"block", borderRadius:0.5}}/> : 
                  <Stack spacing={1} sx={{alignItems:"center",color:"text.secondary"}}><ImageOutlinedIcon sx={{fontSize:38}}/><Typography variant="body2">No image selected</Typography></Stack>}
              </Box>
              {mode === "dataset" && selectedSample && (
                <Box sx={{mt:2, display:"grid", gridTemplateColumns:"1fr 1fr", gap:1.5}}>
                  <Box><Typography variant="caption" color="text.secondary">Technology</Typography><Typography variant="body2" sx={{fontWeight:600}}>{techName(selectedSample.cell_type)}</Typography></Box>
                  <Box><Typography variant="caption" color="text.secondary">Dataset label</Typography><Typography variant="body2" sx={{fontWeight:600}}>{conditionName(selectedSample.label)}</Typography></Box>
                  <Box sx={{gridColumn:"1 / -1"}}><Typography variant="caption" color="text.secondary">Original annotation: {selectedSample.annotation_probability.toFixed(3)}{selectedSample.is_uncertain ? " (uncertain)" : ""}</Typography></Box>
                </Box>
              )}
              {mode === "upload" && <Typography variant="body2" color="text.secondary" sx={{mt:1.5}}>Use an EL image of an individual cell, not a regular daylight photo. The model cannot verify the technology or imaging method.</Typography>}
            </Box>
          </Paper>
          <Paper variant="outlined" sx={{p:{xs:2, sm:2.5}}}>
            <Typography variant="h6" sx={{mb:2}}>Model settings</Typography>
            <Box sx={{display:"grid", gridTemplateColumns:{xs:"1fr", sm:"1fr 1fr"}, gap:1.5}}>
              <FormControl size="small" fullWidth disabled={busy}>
                <InputLabel id="variant-label">Experiment variant</InputLabel>
                <Select labelId="variant-label" label="Experiment variant" value={variant} onChange={event => {setVariant(event.target.value as Variant); clearResult();}}>
                  {Object.entries(variantName).map(([key,label]) => <MenuItem value={key} key={key}>{label}</MenuItem>)}
                </Select>
              </FormControl>
              <FormControl size="small" fullWidth disabled={busy}>
                <InputLabel id="seed-label">Training seed</InputLabel>
                <Select labelId="seed-label" label="Training seed" value={seed} onChange={event => {setSeed(Number(event.target.value)); clearResult();}}>
                  {[42,123,456,789,1024].map(number => <MenuItem key={number} value={number}>{number}</MenuItem>)}
                </Select>
              </FormControl>
              {!comparison && <FormControl fullWidth size="small" disabled={busy} sx={{gridColumn:"1 / -1"}}>
                <InputLabel id="source-label">Source model</InputLabel>
                <Select labelId="source-label" label="Source model" value={source} onChange={event => {setSource(event.target.value as Source); clearResult();}}>
                  <MenuItem value="mono">Monocrystalline-trained CNN</MenuItem>
                  <MenuItem value="poly">Polycrystalline-trained CNN</MenuItem>
                  <MenuItem value="both">Both models</MenuItem>
                </Select>
              </FormControl>}
            </Box>
            {variant === "matched" && <Typography variant="caption" color="text.secondary" sx={{display:"block",mt:1}}>The matched-size variant reuses the main Mono checkpoint.</Typography>}
            <Button fullWidth variant="contained" size="large" startIcon={busy ? <CircularProgress size={18} color="inherit"/> : <PlayArrowIcon/>}
              disabled={busy || (mode === "dataset" ? !selectedSample : !file)} onClick={runInspection} sx={{mt:2}}>
              {busy ? "Analyzing image…" : comparison ? "Run both models" : "Analyze image"}
            </Button>
          </Paper>
        </Stack>
        <Box>
          <Typography variant="h5" sx={{mb:2}}>Prediction results</Typography>
          {error && <Alert severity="error" sx={{mb:2}}>{error}</Alert>}
          {busy ? <Paper variant="outlined" sx={{minHeight:280, display:"grid", placeItems:"center", p:3}}>
            <Stack spacing={2} sx={{alignItems:"center"}}><CircularProgress/><Typography color="text.secondary">Running inference on CPU…</Typography></Stack>
          </Paper> : result ? (
            <Stack spacing={2}>
              <Box sx={{display:"grid", gridTemplateColumns:{xs:"1fr", md:result.predictions.length > 1 ? "repeat(2,minmax(0,1fr))" : "1fr", lg:"1fr", xl:result.predictions.length > 1 ? "repeat(2,minmax(0,1fr))" : "1fr"}, gap:2}}>
                {result.predictions.map(item => <PredictionPanel key={item.source} prediction={item} sample={result.sample}/>)}
              </Box>
              {result.predictions.length === 2 && <Alert severity={result.predictions[0].predicted_label === result.predictions[1].predicted_label ? "info" : "warning"}>
                {result.predictions[0].predicted_label === result.predictions[1].predicted_label ? "Both models predict the same class." : "The two models disagree on this image. Review the saved thresholds and source technologies."}
              </Alert>}
              <Typography variant="body2" color="text.secondary">{result.image.width} × {result.image.height} source pixels. The defect scores are sigmoid outputs, not calibrated probabilities. This research prototype does not replace professional inspection.</Typography>
            </Stack>
          ) : <Paper variant="outlined" sx={{minHeight:300, display:"grid", placeItems:"center", p:3}}>
            <Stack spacing={1} sx={{alignItems:"center",textAlign:"center",maxWidth:320}}>
              <ImageOutlinedIcon sx={{fontSize:42,color:"text.secondary"}}/>
              <Typography variant="h6">Ready for inspection</Typography>
              <Typography color="text.secondary" variant="body2">Choose an image and run the model to view the classification and decision threshold.</Typography>
            </Stack>
          </Paper>}
        </Box>
      </Box>
    </Container>
  );
}
