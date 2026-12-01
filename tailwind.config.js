/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        brand: {
          50: '#f4f7f4',
          100: '#e5ebe5',
          200: '#cedbcd',
          300: '#a7bfa6',
          400: '#7c9e7b',
          500: '#5c805a',
          600: '#466645',
          700: '#385137',
          800: '#2f412e',
          900: '#283628',
          950: '#141d14',
        },
        earth: {
          50: '#faf7f2',
          100: '#f3ece2',
          200: '#e6d8c4',
          300: '#d5be9f',
          400: '#c2a17a',
          500: '#b48a5e',
          600: '#a57650',
          700: '#895e42',
          800: '#704c3a',
          900: '#5d3f32',
        },
        gold: {
          50: '#fbf9ed',
          100: '#f5f0ce',
          200: '#ebe09d',
          300: '#deca64',
          400: '#d1b238',
          500: '#bb9929',
          600: '#9d7620',
          700: '#7d561d',
          800: '#68451f',
          900: '#593b1f',
        }
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        serif: ['Cinzel', 'Playfair Display', 'serif'],
      }
    },
  },
  plugins: [],
}
