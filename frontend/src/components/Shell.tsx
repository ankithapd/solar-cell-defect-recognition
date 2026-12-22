"use client";
import { useState, type ReactNode } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { AppBar, Box, Button, Container, Drawer, IconButton, List, ListItemButton, ListItemText, Stack, Toolbar, Typography } from "@mui/material";
import SolarPowerOutlinedIcon from "@mui/icons-material/SolarPowerOutlined";
import MenuIcon from "@mui/icons-material/Menu";
import CloseIcon from "@mui/icons-material/Close";

const links = [
  {href: "/", label: "Home"},
  {href: "/inspection", label: "Inspection"},
  {href: "/comparison", label: "Comparison"},
  {href: "/research", label: "Research"},
  {href: "/about", label: "About"},
];

export default function Shell({children}: {children: ReactNode}) {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  return (
    <Box sx={{minHeight: "100vh", display: "flex", flexDirection: "column"}}>
      <AppBar position="sticky" color="inherit" elevation={0} sx={{borderBottom: 1, borderColor: "divider", bgcolor: "background.paper"}}>
        <Container maxWidth="xl">
          <Toolbar disableGutters sx={{minHeight: {xs: 64, md: 72}, gap: 2, justifyContent: "space-between"}}>
            <Stack component={Link} href="/" direction="row" spacing={1} sx={{alignItems:"center",textDecoration: "none", color: "text.primary"}}>
              <Box sx={{width: 34, height: 34, bgcolor: "primary.main", color: "white", borderRadius: 1, display: "grid", placeItems: "center"}}>
                <SolarPowerOutlinedIcon fontSize="small"/>
              </Box>
              <Typography variant="h6" sx={{fontSize: 20, letterSpacing: "-0.04em"}}>SolarInspect</Typography>
            </Stack>
            <Stack component="nav" direction="row" spacing={0.5} sx={{display: {xs: "none", md: "flex"}}} aria-label="Main navigation">
              {links.map(link => (
                <Button key={link.href} component={Link} href={link.href} aria-current={pathname === link.href ? "page" : undefined}
                  color={pathname === link.href ? "primary" : "inherit"}
                  sx={{borderRadius: 0, borderBottom: "2px solid", borderColor: pathname === link.href ? "primary.main" : "transparent", px: 1.5, py: 2.5}}>
                  {link.label}
                </Button>
              ))}
            </Stack>
            <Button component={Link} href="/inspection" variant="contained" sx={{display: {xs: "none", md: "inline-flex"}}}>Inspect a cell</Button>
            <IconButton aria-label="Open navigation" onClick={() => setOpen(true)} sx={{display: {xs: "inline-flex", md: "none"}}}><MenuIcon/></IconButton>
          </Toolbar>
        </Container>
      </AppBar>
      <Drawer anchor="right" open={open} onClose={() => setOpen(false)}>
        <Box sx={{width: 260, p: 2}}>
          <Stack direction="row" sx={{justifyContent:"space-between",alignItems:"center"}}>
            <Typography variant="h6">SolarInspect</Typography>
            <IconButton aria-label="Close navigation" onClick={() => setOpen(false)}><CloseIcon/></IconButton>
          </Stack>
          <List aria-label="Main navigation">
            {links.map(link => <ListItemButton key={link.href} component={Link} href={link.href} selected={pathname === link.href} onClick={() => setOpen(false)}><ListItemText primary={link.label}/></ListItemButton>)}
          </List>
        </Box>
      </Drawer>
      <Box component="main" sx={{flex: 1}}>{children}</Box>
      <Box component="footer" sx={{borderTop: 1, borderColor: "divider", bgcolor: "background.paper", mt: 5}}>
        <Container maxWidth="xl" sx={{py: 3}}>
          <Stack direction={{xs: "column", sm: "row"}} spacing={1} sx={{justifyContent:"space-between"}}>
            <Typography variant="body2" color="text.secondary">SolarInspect · ELPV research prototype</Typography>
            <Typography variant="body2" color="text.secondary">University of Europe for Applied Sciences</Typography>
          </Stack>
        </Container>
      </Box>
    </Box>
  );
}
