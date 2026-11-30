import type { Metadata } from "next";
import { Hanken_Grotesk, IBM_Plex_Mono, Newsreader } from "next/font/google";
import { connection } from "next/server";
import type { ReactNode } from "react";
import { SiteHeader } from "@/components/SiteHeader";
import "./globals.css";

const display = Newsreader({
  variable: "--font-newsreader",
  subsets: ["latin"],
});

const interfaceFont = Hanken_Grotesk({
  variable: "--font-hanken-grotesk",
  subsets: ["latin"],
});

const evidence = IBM_Plex_Mono({
  variable: "--font-plex-mono",
  subsets: ["latin"],
  weight: ["400", "500"],
});

export const metadata: Metadata = {
  title: "ProofMatch",
  description: "Loan offers you can check. Demo data only.",
};

export default async function RootLayout({ children }: { children: ReactNode }) {
  // Every page is rendered per request so the script nonce from the request
  // proxy can be applied to it.
  await connection();
  return (
    <html
      lang="en"
      className={`${display.variable} ${interfaceFont.variable} ${evidence.variable} h-full antialiased`}
    >
      <body className="flex min-h-full flex-col">
        <a
          href="#main"
          className="sr-only rounded-control bg-surface px-4 py-2 text-ink focus:not-sr-only focus:absolute focus:left-4 focus:top-2 focus:z-10 focus:inline-flex focus:min-h-11 focus:items-center"
        >
          Skip to content
        </a>
        <SiteHeader />
        {children}
      </body>
    </html>
  );
}
