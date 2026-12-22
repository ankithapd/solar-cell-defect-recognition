import { Box, Typography } from "@mui/material";

export default function PageIntro({title, description}: {title: string; description: string}) {
  return <Box sx={{mb: 4}}>
    <Typography component="h1" variant="h2" sx={{fontSize: {xs: 34, sm: 44}, mb: 1}}>{title}</Typography>
    <Typography color="text.secondary" sx={{maxWidth: 760}}>{description}</Typography>
  </Box>;
}
