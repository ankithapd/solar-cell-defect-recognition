"use client";
import Link from "next/link";
import { Box, Button, Container, Divider, Stack, Typography } from "@mui/material";
import ArrowForwardIcon from "@mui/icons-material/ArrowForward";
import UploadFileOutlinedIcon from "@mui/icons-material/UploadFileOutlined";
import CompareArrowsIcon from "@mui/icons-material/CompareArrows";
import InsightsOutlinedIcon from "@mui/icons-material/InsightsOutlined";
import HomeGallery from "@/components/HomeGallery";

const features = [
  {title: "Inspect an EL image", text: "Upload an electroluminescence image or choose a held-out ELPV specimen. Examine the model’s defect score and classification.", href: "/inspection", icon: <UploadFileOutlinedIcon/>},
  {title: "Compare trained models", text: "Test the same image with monocrystalline- and polycrystalline-trained models and compare their decisions.", href: "/comparison", icon: <CompareArrowsIcon/>},
  {title: "Explore research findings", text: "Review evaluation metrics, cross-technology performance gaps and uncertainty across five training seeds.", href: "/research", icon: <InsightsOutlinedIcon/>},
];

const stats = [
  ["2,624", "ELPV images"],
  ["25", "Trained models"],
  ["60", "Test evaluations"],
  ["2", "Cell technologies"],
];

export default function Home() {
  return (
    <Box sx={{bgcolor: "#fff", color: "#142631"}}>
      <Container maxWidth="xl" sx={{pt: {xs: 1.5, md: 3}, px: {xs: 1.5, sm: 3}}}>
        <Box component="section" sx={{
          position: "relative", isolation: "isolate", overflow: "hidden",
          borderRadius: {xs: "16px", md: "24px"}, bgcolor: "#d8edf8",
          minHeight: {md: 550, lg: 640}, display: "flex", flexDirection: "column", justifyContent: "center",
        }}>
          <Box component="img" src="/images/solar-rooftop.webp" alt="Illustrative photograph of solar modules on a modern research facility under a blue sky"
            sx={{display: "block", width: "100%", height: {xs: 250, sm: 340, md: "100%"}, objectFit: "cover",
              objectPosition: {xs: "64% 76%", md: "60% center"}, position: {xs: "relative", md: "absolute"},
              inset: {md: 0}, zIndex: -2, order: {xs: 2, md: 0}}}/>
          <Box aria-hidden="true" sx={{display: {xs: "none", md: "block"}, position: "absolute", inset: 0, zIndex: -1,
             background: "linear-gradient(90deg, rgba(234,247,252,0.98) 0%, rgba(234,247,252,0.93) 25%, rgba(234,247,252,0.75) 43%, rgba(234,247,252,0.12) 67%, rgba(234,247,252,0) 84%)"}}/>
          <Box sx={{px: {xs: 3, sm: 5, md: 6, lg: 8}, py: {xs: 4.5, sm: 6, md: 8}, maxWidth: {md: 630, lg: 785}, order: {xs: 1, md: 0}}}>
            <Typography component="h1" variant="h1" sx={{
              fontSize: {xs: "2.55rem", sm: "3.4rem", md: "3.7rem", lg: "4.65rem"},
              lineHeight: 1.06, fontWeight: 700, letterSpacing: "-0.045em", color: "#102632",
              maxWidth: {xs: 620, md: 630}, textWrap: "balance",
            }}>
              A clearer view of solar cell defects.
            </Typography>
            <Typography sx={{fontSize: {xs: 16, sm: 18, lg: 19}, color: "#304854", maxWidth: 480, mt: {xs: 2, md: 3}, lineHeight: 1.65}}>
              Discover how machine learning recognizes defects in solar cells — and how well it works across different photovoltaic technologies.
            </Typography>
            <Stack direction={{xs: "column", sm: "row"}} spacing={1.5} sx={{mt: {xs: 3, md: 4}, alignItems: {xs: "stretch", sm: "center"}}}>
              <Button component={Link} href="/inspection" variant="contained" size="large" endIcon={<ArrowForwardIcon/>}
                sx={{bgcolor: "#122d3a", color: "#fff", borderRadius: "8px", py: 1.6, px: 2.5, "&:hover": {bgcolor: "#214c5e"}}}>
                Try the inspection demo
              </Button>
              <Button component={Link} href="/research" variant="outlined" size="large"
                sx={{color: "#122d3a", borderColor: "#54717c", bgcolor: "rgba(255,255,255,0.48)", borderRadius: "8px", py: 1.6, px: 2.5, "&:hover": {bgcolor: "#fff", borderColor: "#122d3a"}}}>
                View research results
              </Button>
            </Stack>
          </Box>
        </Box>

        <Box component="section" aria-label="Research at a glance" sx={{
          display: "grid", gridTemplateColumns: {xs: "repeat(2,minmax(0,1fr))", md: "repeat(4,minmax(0,1fr))"},
          py: {xs: 3, md: 4}, px: {xs: 0, md: 3}, borderBottom: "1px solid", borderColor: "#dce5e9"
        }}>
          {stats.map(([value, label], i) => <Box key={label} sx={{
            px: {xs: 2, sm: 3, md: 4}, py: {xs: 2, md: 1},
            borderLeft: {xs: i % 2 ? "1px solid" : "none", md: i ? "1px solid" : "none"},
            borderColor: "#dce5e9",
          }}>
            <Typography component="p" variant="h4" sx={{fontSize: {xs: 32, md: 42}, fontWeight: 700, letterSpacing: "-0.04em", fontVariantNumeric: "tabular-nums"}}>{value}</Typography>
            <Typography sx={{color: "#526772", fontSize: {xs: 14, md: 15}, mt: 0.4}}>{label}</Typography>
          </Box>)}
        </Box>

        <Box component="section" sx={{py: {xs: 6, md: 8}, px: {xs: 1.5, md: 4}}}>
          <Box sx={{display: "grid", gridTemplateColumns: {xs: "1fr", md: "0.95fr 1.05fr"}, gap: {xs: 4, md: 8}, alignItems: "center"}}>
            <Box>
              <Typography component="h2" variant="h2" sx={{fontSize: {xs: 30, md: 40}, maxWidth: 540}}>
                Different solar cells. One research question.
              </Typography>
              <Typography sx={{color: "#536873", mt: 2, maxWidth: 540}}>
                Monocrystalline and polycrystalline cells have different visual patterns.
                A defect recognition model that performs well on one technology might not work as well on the other.
              </Typography>
              <Typography sx={{color: "#536873", mt: 1.5, maxWidth: 540}}>
                Our study compares both transfer directions with within-type baselines on held-out ELPV images.
              </Typography>
              <Button component={Link} href="/about" endIcon={<ArrowForwardIcon/>} sx={{px: 0, mt: 2, color: "#176658"}}>Read the methodology</Button>
            </Box>
            <HomeGallery/>
          </Box>
        </Box>
        <Divider sx={{borderColor: "#dce5e9"}}/>
        <Box component="section" sx={{py: {xs: 5, md: 7}, px: {xs: 1.5, md: 4}}}>
          <Typography component="h2" variant="h2" sx={{fontSize: {xs: 30, md: 37}, mb: 3}}>Explore the project</Typography>
          <Box sx={{display: "grid", gridTemplateColumns: {xs: "1fr", md: "repeat(3,minmax(0,1fr))"}, gap: {xs: 3, md: 4}}}>
            {features.map(item => (
              <Box key={item.href} sx={{display: "flex", flexDirection: "column", alignItems: "flex-start", gap: 1.4, pt: 2.5, borderTop: "2px solid", borderColor: "#ccdade"}}>
                <Box sx={{color: "#176658", "& .MuiSvgIcon-root": {fontSize: 30}}}>{item.icon}</Box>
                <Typography component="h3" variant="h6">{item.title}</Typography>
                <Typography variant="body2" sx={{color: "#536873", flex: 1, maxWidth: 370}}>{item.text}</Typography>
                <Button component={Link} href={item.href} endIcon={<ArrowForwardIcon/>} sx={{px: 0, color: "#176658"}}>Open {item.href.slice(1)}</Button>
              </Box>
            ))}
          </Box>
        </Box>
        <Box component="section" sx={{p: {xs: 3, md: 5}, borderRadius: 2, bgcolor: "#eaf3f2", display: "grid", gridTemplateColumns: {xs: "1fr", md: "0.8fr 1.2fr"}, gap: {xs: 2, md: 5}, alignItems: "center", mb: 1}}>
          <Typography component="h2" variant="h2" sx={{fontSize: {xs: 27, md: 34}}}>What the experiments found</Typography>
          <Box>
            <Typography sx={{color: "#3d5a5a"}}>Cross-type F1-score and AUROC declined in both directions. The difference between the two transfer gaps was not statistically established by our bootstrap analysis.</Typography>
            <Button component={Link} href="/research" endIcon={<ArrowForwardIcon/>} sx={{px: 0, mt: 1, color: "#176658"}}>Explore the results</Button>
          </Box>
        </Box>
      </Container>
      <Box sx={{height: {xs: 24, md: 40}}}/>
    </Box>
  );
}
