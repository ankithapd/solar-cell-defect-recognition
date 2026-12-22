import type { Metadata } from "next";
import { AppRouterCacheProvider } from "@mui/material-nextjs/v16-appRouter";
import Providers from "@/components/Providers";
import Shell from "@/components/Shell";

export const metadata: Metadata = {
  title: "SolarInspect | Photovoltaic cell research",
  description: "Electroluminescence solar cell defect classification and cross-technology research.",
};
export default function RootLayout({children}: Readonly<{children: React.ReactNode}>) {
  return (
    <html lang="en">
      <body>
        <AppRouterCacheProvider>
          <Providers><Shell>{children}</Shell></Providers>
        </AppRouterCacheProvider>
      </body>
    </html>
  );
}
