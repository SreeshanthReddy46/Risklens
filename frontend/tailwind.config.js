/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#FEFEFA",
        ink: "#09090B",
        signal: "#4CBB17"
      }
    }
  },
  plugins: []
};