"use client";
import { createTheme, ThemeProvider } from "@mui/material/styles";
import CssBaseline from "@mui/material/CssBaseline";
import type { ReactNode } from "react";

const theme = createTheme({
  palette: {
    mode: "light",
    primary: {main: "#176658", dark: "#104b41", light: "#6a9887", contrastText: "#ffffff"},
    secondary: {main: "#394a5d"},
    background: {default: "#f6f7f4", paper: "#ffffff"},
    text: {primary: "#1d2b29", secondary: "#53615d"},
    divider: "#dce2dc",
    error: {main: "#a9362d"},
    warning: {main: "#a45b1d"},
    success: {main: "#176658"},
  },
  shape: {borderRadius: 8},
  typography: {
    fontFamily: 'Arial, "Helvetica Neue", Helvetica, sans-serif',
    h1: {fontWeight: 700, letterSpacing: "-0.045em", lineHeight: 1.07},
    h2: {fontWeight: 700, letterSpacing: "-0.025em", lineHeight: 1.18},
    h3: {fontWeight: 700, letterSpacing: "-0.025em"},
    h4: {fontWeight: 700, letterSpacing: "-0.02em"},
    h5: {fontWeight: 700},
    h6: {fontWeight: 700},
    body1: {lineHeight: 1.65},
    body2: {lineHeight: 1.6},
    button: {fontWeight: 600, textTransform: "none", letterSpacing: 0},
  },
  components: {
    MuiButton: {defaultProps: {disableElevation: true}, styleOverrides: {root: {borderRadius: 6, padding: "10px 18px"}}},
    MuiPaper: {defaultProps: {elevation: 0}, styleOverrides: {root: {backgroundImage: "none"}}},
    MuiTableCell: {styleOverrides: {head: {fontWeight: 700, backgroundColor: "#f1f3ef"}, root: {borderColor: "#e0e5df"}}},
    MuiOutlinedInput: {styleOverrides: {root: {backgroundColor: "#fff"}}},
    MuiCard: {defaultProps: {variant: "outlined"}},
    MuiAlert: {styleOverrides: {root: {alignItems: "center"}}},
  },
});

export default function Providers({children}: {children: ReactNode}) {
  return <ThemeProvider theme={theme}><CssBaseline />{children}</ThemeProvider>;
}
