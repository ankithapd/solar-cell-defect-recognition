"use client";
import Link from "next/link";
import { Box, Button, Container, Divider, Paper, Stack, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Typography } from "@mui/material";
import ArrowForwardIcon from "@mui/icons-material/ArrowForward";
import PageIntro from "@/components/PageIntro";

const splits = [["Mono",687,172,215],["Poly",992,248,310],["Total",1679,420,525]];
const methods = [
  ["Dataset","2,624 grayscale EL images from the publicly available ELPV benchmark."],
  ["Classification","Probabilities 0 and 1/3 map to functional; 2/3 and 1 map to defective."],
  ["Model","Custom three-block CNN: 32, 64 and 128 convolution channels; batch normalization, ReLU, pooling and dropout. 224,097 trainable parameters."],
  ["Training","128 × 128 inputs, augmentation on training images, source-specific normalization, weighted binary cross-entropy, Adam, early stopping and five fixed seeds."],
  ["Evaluation","Two source models evaluated on both fixed target test sets; recall, F1-score and AUROC as primary metrics."],
  ["Sensitivity","Repeat with equal training sizes and with uncertain annotations excluded."],
];

export default function AboutPage() {
  return (
    <Container maxWidth="lg" sx={{py:{xs:4,md:6}}}>
      <PageIntro title="About the project" description="Solar Cell Defect Recognition Across Photovoltaic Technologies (ELPV). A joint Advanced Research Methodology and Pattern Recognition university project."/>
      <Stack spacing={3}>
        <Paper variant="outlined" sx={{p:{xs:2.5,md:4}}}>
          <Typography variant="h5" sx={{mb:1.5}}>Research question</Typography>
          <Typography sx={{fontSize:18}}>How well can a CNN trained on one solar cell technology detect defects in images from another technology?</Typography>
          <Divider sx={{my:2.5}}/>
          <Typography color="text.secondary">We study direct cross-domain generalization without adapting the model to target-domain data. The four controlled configurations compare Mono-to-Poly and Poly-to-Mono transfer against within-technology reference models.</Typography>
        </Paper>
        <Paper variant="outlined" sx={{p:{xs:2.5,md:4}}}>
          <Typography variant="h5" sx={{mb:2}}>Methodology</Typography>
          <Stack divider={<Divider/>} spacing={2}>{methods.map(([label,description])=><Box key={label} sx={{display:"grid",gridTemplateColumns:{xs:"1fr",sm:"144px 1fr"},gap:1.5}}><Typography sx={{fontWeight:700}}>{label}</Typography><Typography color="text.secondary">{description}</Typography></Box>)}</Stack>
        </Paper>
        <Paper variant="outlined" sx={{p:{xs:2.5,md:4}}}>
          <Typography variant="h5" sx={{mb:1}}>Dataset and fixed splits</Typography>
          <Typography color="text.secondary" sx={{mb:2}}>Each cell type is split separately into training, validation and held-out testing subsets.</Typography>
          <TableContainer><Table size="small">
            <TableHead><TableRow>{["Technology","Training","Validation","Test"].map((item,i)=><TableCell key={item} align={i===0?"left":"right"}>{item}</TableCell>)}</TableRow></TableHead>
            <TableBody>{splits.map(row=><TableRow key={row[0]}>{row.map((item,i)=><TableCell key={i} align={i===0?"left":"right"}>{item.toLocaleString()}</TableCell>)}</TableRow>)}</TableBody>
          </Table></TableContainer>
          <Button href="https://github.com/zae-bayern/elpv-dataset" target="_blank" rel="noopener noreferrer" endIcon={<ArrowForwardIcon/>} sx={{px:0,mt:2}}>Original ELPV dataset</Button>
        </Paper>
        <Paper variant="outlined" sx={{p:{xs:2.5,md:4}}}>
          <Typography variant="h5" sx={{mb:1.5}}>Limitations</Typography>
          <Box component="ul" sx={{pl:2.5,my:0,color:"text.secondary"}}>
            <li>One benchmark dataset cannot establish generalization to every camera, module or real-world inspection environment.</li>
            <li>Related cells from the same PV module may appear in multiple splits; module-level dependence cannot be excluded.</li>
            <li>Sigmoid defect scores are not calibrated probabilities, and the classifier is not a defect-localization system.</li>
            <li>The application is an academic research prototype, not a validated industrial quality-control service. The ELPV images are subject to their original dataset license.</li>
          </Box>
        </Paper>
        <Button component={Link} href="/research" variant="contained" endIcon={<ArrowForwardIcon/>} sx={{alignSelf:"flex-start"}}>Explore research results</Button>
      </Stack>
    </Container>
  );
}
